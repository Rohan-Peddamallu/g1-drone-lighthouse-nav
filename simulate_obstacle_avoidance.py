#!/usr/bin/env python3
"""Offline simulation of the obstacle-avoidance controller in
g1_desktop_controller.py, against a unicycle plant.

The obstacle is an infinite-height cylinder centered on the obstacle drone's
(x, y) -- so in the floor plane it's just a circle of OBSTACLE_RADIUS_M.

WHY THIS DUPLICATES THE CONTROLLER LOGIC
----------------------------------------
g1_desktop_controller.py imports rclpy at module scope, which is only
importable inside a sourced ROS environment. Rather than require that just to
run a geometry check, the control law below is a hand-mirrored copy. The
constants and the projection math MUST be kept in sync with the real node --
if you retune there, retune here and re-run.

WHAT IT CHECKS
--------------
Each scenario reports PASS/FAIL against three failure modes the projection
filter is genuinely vulnerable to:
  - COLLISION : robot center came within COLLISION_DIST_M of obstacle center
  - STALL     : ran the full time limit without reaching the goal (local
                minimum / oscillation, or a cone-clamp deadlock)
  - UNREACHABLE: goal sits inside the safety boundary, so no valid pose satisfies
                both constraints -- the robot can never report arrival

    python3 simulate_obstacle_avoidance.py
    python3 simulate_obstacle_avoidance.py --png obstacle_sim.png
"""
import argparse
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle

# ---- constants mirrored from g1_desktop_controller.py ---------------------
MOUNT_YAW_OFFSET_RAD = 0.0

OBSTACLE_RADIUS_M = 0.203
ROBOT_RADIUS_M = 0.25
COLLISION_DIST_M = OBSTACLE_RADIUS_M + ROBOT_RADIUS_M      # 0.453
SAFE_DIST_M = COLLISION_DIST_M + 0.10                      # 0.553
CBF_ALPHA = 1.5
OBSTACLE_SAFETY_M = SAFE_DIST_M + 0.45                     # 1.003
OBSTACLE_TANGENT_GAIN = 0.6

KP_LINEAR = 0.3
KP_ANGULAR = 0.6
MAX_SPEED = 0.6
MAX_YAW_SPEED = 0.7
MIN_SPEED = 0.5
MIN_YAW_SPEED = 0.65

ALIGN_TOL_RAD = math.radians(10.0)
DRIFT_TOL_RAD = math.radians(25.0)
GOAL_TOL_M = 0.10
ARRIVE_TICKS = 5
RATE_HZ = 10.0

CONTROL_DT = 1.0 / RATE_HZ
PHYSICS_DT = 0.005

COLOR_ALIGN = "#4B4FC4"
COLOR_MARCH = "#0C7566"
COLOR_INSIDE = "#C43030"
COLOR_GOAL = "#AC2C68"
COLOR_OBSTACLE = "#B0590A"


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def clamp_with_floor(value, floor, ceiling):
    v = max(-ceiling, min(ceiling, value))
    if 0.0 < v < floor:
        return floor
    if -floor < v < 0.0:
        return -floor
    return v


class CircleBarrier:
    """Mirrors CircleBarrier in the controller.
    __call__(x, y, ox, oy) -> (h, (dh_dx, dh_dy)) or None."""

    name = "analytic-circle"

    def __call__(self, x, y, ox, oy):
        ax, ay = x - ox, y - oy
        d = math.hypot(ax, ay)
        if d < 1e-3:
            return None
        return d - SAFE_DIST_M, (ax / d, ay / d)


class ObstacleSim:
    def __init__(self, start, start_yaw_deg, goal, obstacle,
                 obstacle_vel=(0.0, 0.0), barrier=None):
        self.barrier = barrier or CircleBarrier()
        self.x, self.y = start
        self.yaw = math.radians(start_yaw_deg)
        self.goal_x, self.goal_y = goal
        self.ox, self.oy = obstacle
        self.ovx, self.ovy = obstacle_vel

        self.state = "ALIGN"
        self.blocked = False
        self.arrived = False
        self.arrived_ticks = 0
        self.cmd = (0.0, 0.0)
        self.t = 0.0
        self.min_obstacle_dist = float("inf")

        self.hist = {"t": [], "x": [], "y": [], "ox": [], "oy": [],
                     "dist_goal": [], "dist_obs": [], "state": []}

    # -- mirrors safe_velocity() ------------------------------------------
    def safe_velocity(self, ex, ey):
        """Goal-seeking velocity projected onto the safe half-plane.

        Returns (target_angle, speed). No blocked/unblocked switch.
        """
        goal_dist = math.hypot(ex, ey)
        ax, ay = ex / goal_dist, ey / goal_dist
        goal_angle = math.atan2(ay, ax)

        speed_nom = min(MAX_SPEED, KP_LINEAR * goal_dist)
        vx, vy = speed_nom * ax, speed_nom * ay

        res = self.barrier(self.x, self.y, self.ox, self.oy)
        if res is None:
            return goal_angle, 0.0
        h, (gx, gy) = res
        grad_norm = math.hypot(gx, gy)
        if grad_norm < 1e-6:
            return goal_angle, 0.0

        hx, hy = gx / grad_norm, gy / grad_norm
        tx, ty = -hy, hx
        if tx * ax + ty * ay < 0.0:
            tx, ty = -tx, -ty

        # Symmetry-breaking tangential bias (tie-breaker, not the mechanism).
        d = math.hypot(self.x - self.ox, self.y - self.oy)
        if d < OBSTACLE_SAFETY_M:
            closeness = (OBSTACLE_SAFETY_M - d) / OBSTACLE_SAFETY_M
            goal_fade = min(1.0, goal_dist / OBSTACLE_SAFETY_M)
            bias = OBSTACLE_TANGENT_GAIN * closeness * goal_fade * speed_nom
            vx += bias * tx
            vy += bias * ty

        # Projection onto {v : grad_h . v >= -CBF_ALPHA * h}, unit-gradient form.
        approach = hx * vx + hy * vy
        limit = -CBF_ALPHA * h / grad_norm
        if approach < limit:
            corr = limit - approach
            vx += corr * hx
            vy += corr * hy

        speed = math.hypot(vx, vy)
        if speed < 1e-6:
            return goal_angle, 0.0

        # Second projection, in DIRECTION space, at the realized (floored)
        # speed: the velocity must lie in a cone of half-angle
        # arccos(-a*h/s) about away_hat. Always feasible, so no deadlock.
        realized = clamp_with_floor(speed, MIN_SPEED, MAX_SPEED)
        away_angle = math.atan2(hy, hx)
        psi = wrap(math.atan2(vy, vx) - away_angle)

        cos_min = -CBF_ALPHA * h / (realized * grad_norm)
        if cos_min > 1.0:
            return away_angle, realized      # deep inside: straight out
        psi_max = math.acos(max(-1.0, cos_min))
        if abs(psi) > psi_max:
            psi = math.copysign(psi_max, psi)

        return wrap(away_angle + psi), realized

    def march_is_safe(self, speed):
        """Mirrors march_is_safe(): check the FLOORED command against the
        barrier along the robot's actual heading."""
        res = self.barrier(self.x, self.y, self.ox, self.oy)
        if res is None:
            return False
        h, (gx, gy) = res
        approach = speed * (gx * math.cos(self.yaw) + gy * math.sin(self.yaw))
        return approach >= -CBF_ALPHA * h

    # -- mirrors control_loop() -------------------------------------------
    def control_loop(self):
        ex = self.goal_x - self.x
        ey = self.goal_y - self.y
        dist = math.hypot(ex, ey)

        if dist < GOAL_TOL_M:
            self.arrived_ticks += 1
            if self.arrived_ticks >= ARRIVE_TICKS:
                self.arrived = True
                self.state = "ARRIVED"
            self.cmd = (0.0, 0.0)   # publishes nothing -> watchdog stops robot
            return
        self.arrived_ticks = 0

        # +GOAL_TOL_M: arrival triggers anywhere in that radius, so the nearest
        # arrival-eligible point sits that much closer to the obstacle.
        if (math.hypot(self.goal_x - self.ox, self.goal_y - self.oy)
                < SAFE_DIST_M + GOAL_TOL_M):
            self.state = "UNREACHABLE"
            self.cmd = (0.0, 0.0)
            return

        heading = self.yaw + MOUNT_YAW_OFFSET_RAD
        target_angle, speed = self.safe_velocity(ex, ey)
        yaw_error = wrap(target_angle - heading)
        # Reported for plotting: the projection is active this tick.
        d_now = math.hypot(self.x - self.ox, self.y - self.oy)
        self.blocked = d_now < SAFE_DIST_M

        if self.state in ("ALIGN", "HOLD", "ARRIVED", "UNREACHABLE"):
            if abs(yaw_error) <= ALIGN_TOL_RAD:
                self.state = "MARCH"
                self.cmd = (0.0, 0.0)
                return
            self.state = "ALIGN"
            self.cmd = (0.0, clamp_with_floor(KP_ANGULAR * yaw_error,
                                              MIN_YAW_SPEED, MAX_YAW_SPEED))
        else:  # MARCH
            if abs(yaw_error) > DRIFT_TOL_RAD:
                self.state = "ALIGN"
                self.cmd = (0.0, 0.0)
                return
            # Only trips inside the DRIFT_TOL band. Turn toward the safe
            # heading rather than stopping, or ALIGN<->MARCH ping-pongs.
            vx = speed
            if not self.march_is_safe(vx):
                self.cmd = (0.0, clamp_with_floor(KP_ANGULAR * yaw_error,
                                                  MIN_YAW_SPEED, MAX_YAW_SPEED))
                return
            self.cmd = (vx, 0.0)

    def integrate(self, dt):
        vx, wz = self.cmd
        self.yaw = wrap(self.yaw + wz * dt)
        self.x += vx * math.cos(self.yaw) * dt
        self.y += vx * math.sin(self.yaw) * dt
        self.ox += self.ovx * dt
        self.oy += self.ovy * dt
        self.t += dt

    def run(self, limit_s=60.0):
        accum = 0.0
        while self.t < limit_s and not self.arrived:
            accum += PHYSICS_DT
            if accum >= CONTROL_DT:
                accum -= CONTROL_DT
                self.control_loop()
            self.integrate(PHYSICS_DT)

            d_obs = math.hypot(self.x - self.ox, self.y - self.oy)
            self.min_obstacle_dist = min(self.min_obstacle_dist, d_obs)
            h = self.hist
            h["t"].append(self.t)
            h["x"].append(self.x)
            h["y"].append(self.y)
            h["ox"].append(self.ox)
            h["oy"].append(self.oy)
            h["dist_goal"].append(math.hypot(self.goal_x - self.x,
                                             self.goal_y - self.y))
            h["dist_obs"].append(d_obs)
            h["state"].append(self.state)
        return self.arrived


def evaluate(sim, name, limit_s):
    """Returns (verdict, [notes]) -- verdict is PASS or FAIL."""
    notes = []
    failed = False

    goal_obs_dist = math.hypot(sim.goal_x - sim.hist["ox"][-1],
                               sim.goal_y - sim.hist["oy"][-1])
    if goal_obs_dist < SAFE_DIST_M + GOAL_TOL_M:
        notes.append(
            f"UNREACHABLE: goal is {goal_obs_dist:.2f} m from obstacle center, "
            f"inside the {SAFE_DIST_M + GOAL_TOL_M:.2f} m boundary+tolerance radius -- no pose satisfies both")
        if sim.hist["state"][-1] == "UNREACHABLE":
            notes.append("correctly detected and held instead of grinding")
        else:
            failed = True

    if sim.min_obstacle_dist < COLLISION_DIST_M:
        notes.append(
            f"COLLISION: closest approach {sim.min_obstacle_dist:.3f} m < "
            f"{COLLISION_DIST_M:.3f} m (surfaces touched)")
        failed = True
    else:
        margin = sim.min_obstacle_dist - COLLISION_DIST_M
        notes.append(f"closest approach {sim.min_obstacle_dist:.3f} m "
                     f"({margin:+.3f} m clear of contact)")

    if sim.arrived:
        notes.append(f"reached goal in {sim.t:.1f} s")
    elif sim.hist["state"][-1] == "UNREACHABLE":
        pass
    else:
        notes.append(f"STALL: still {sim.hist['dist_goal'][-1]:.2f} m from goal "
                     f"after {limit_s:.0f} s")
        failed = True

    inside_ticks = sum(1 for d in sim.hist["dist_obs"] if d < SAFE_DIST_M)
    if inside_ticks:
        notes.append(f"spent {inside_ticks * PHYSICS_DT:.1f} s inside the boundary "
                     f"")

    return ("FAIL" if failed else "PASS"), notes


SCENARIOS = [
    # name, start, yaw_deg, goal, obstacle, obstacle_vel, limit_s
    ("Obstacle dead-center between robot and goal",
     (0.0, 0.0), 90.0, (0.0, 3.0), (0.0, 1.5), (0.0, 0.0), 60.0),
    ("Obstacle offset 0.5 m to the side of the path",
     (0.0, 0.0), 90.0, (0.0, 3.0), (0.5, 1.5), (0.0, 0.0), 60.0),
    ("Obstacle parked right next to the goal",
     (0.0, 0.0), 90.0, (0.0, 3.0), (0.4, 2.9), (0.0, 0.0), 60.0),
    ("Obstacle drifting across the path",
     (0.0, 0.0), 90.0, (0.0, 3.0), (-1.2, 1.5), (0.12, 0.0), 60.0),
]


def plot_all(results, path):
    n = len(results)
    fig, axes = plt.subplots(1, n, figsize=(4.3 * n, 4.9), dpi=140)
    if n == 1:
        axes = [axes]

    for ax, (name, sim, verdict, notes) in zip(axes, results):
        h = sim.hist
        ax.set_aspect("equal")
        ax.grid(True, color="#D3DAE2", lw=0.7)
        ax.set_axisbelow(True)
        ax.set_xlabel("X (m)")
        ax.set_ylabel("Y (m)")

        vcolor = "#0C7566" if verdict == "PASS" else "#C43030"
        ax.set_title(f"{name}\n{verdict}", fontsize=9, loc="left", pad=8,
                     color=vcolor, fontweight="bold")

        # obstacle zones drawn at final obstacle position
        ox, oy = h["ox"][-1], h["oy"][-1]
        for r, c, a, label in ((OBSTACLE_SAFETY_M, COLOR_OBSTACLE, 0.07, "influence"),
                               (SAFE_DIST_M, COLOR_INSIDE, 0.10, "boundary"),
                               (OBSTACLE_RADIUS_M, COLOR_OBSTACLE, 0.55, "cylinder")):
            ax.add_patch(Circle((ox, oy), r, color=c, alpha=a, zorder=1))
        if sim.ovx or sim.ovy:
            ax.plot(h["ox"], h["oy"], "--", color=COLOR_OBSTACLE, lw=1.2,
                    alpha=0.7, zorder=2)

        for phase, color, lw, z in (("ALIGN", COLOR_ALIGN, 5.0, 3),
                                    ("MARCH", COLOR_MARCH, 2.4, 4),
                                    ("HOLD", COLOR_INSIDE, 5.0, 5)):
            xs = [h["x"][i] if s == phase else math.nan
                  for i, s in enumerate(h["state"])]
            ys = [h["y"][i] if s == phase else math.nan
                  for i, s in enumerate(h["state"])]
            ax.plot(xs, ys, color=color, lw=lw, solid_capstyle="round", zorder=z)

        ax.plot([sim.goal_x], [sim.goal_y], "*", color=COLOR_GOAL,
                markersize=17, zorder=6)
        ax.add_patch(Circle((sim.goal_x, sim.goal_y), GOAL_TOL_M,
                            fill=False, ec=COLOR_GOAL, lw=1.1, ls=":", zorder=6))
        ax.plot([h["x"][0]], [h["y"][0]], "o", color="#333", markersize=6, zorder=6)

    handles = [
        Line2D([], [], color=COLOR_MARCH, lw=2.4, label="MARCH"),
        Line2D([], [], color=COLOR_ALIGN, lw=5.0, label="ALIGN (turn in place)"),
        Line2D([], [], color=COLOR_INSIDE, lw=5.0, label="HOLD (stale pose)"),
        Line2D([], [], color=COLOR_OBSTACLE, lw=6, alpha=0.4,
               label="cylinder / boundary / influence"),
        Line2D([], [], color=COLOR_GOAL, marker="*", lw=0, markersize=13,
               label="goal"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False,
               fontsize=9, bbox_to_anchor=(0.5, -0.015))
    fig.suptitle(f"G1 obstacle avoidance  ·  r={OBSTACLE_RADIUS_M:.3f} m cylinder, "
                 f"velocity projection (CBF safety filter)",
                 fontsize=11, y=0.99)
    fig.tight_layout(rect=[0, 0.06, 1, 0.96])
    fig.savefig(path, bbox_inches="tight")
    print(f"\nWrote {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--png", default="obstacle_sim.png")
    args = ap.parse_args()

    print(f"Geometry:  cylinder r={OBSTACLE_RADIUS_M:.3f}  robot r={ROBOT_RADIUS_M:.3f}")
    print(f"           collision {COLLISION_DIST_M:.3f} m | "
          f"boundary {SAFE_DIST_M:.3f} m | influence {OBSTACLE_SAFETY_M:.3f} m\n")

    results = []
    n_fail = 0
    for name, start, yaw, goal, obs, ovel, limit_s in SCENARIOS:
        sim = ObstacleSim(start, yaw, goal, obs, ovel)
        sim.run(limit_s=limit_s)
        verdict, notes = evaluate(sim, name, limit_s)
        n_fail += verdict == "FAIL"
        print(f"[{verdict}] {name}")
        for note in notes:
            print(f"         - {note}")
        print()
        results.append((name, sim, verdict, notes))

    plot_all(results, args.png)
    print(f"{len(SCENARIOS) - n_fail}/{len(SCENARIOS)} scenarios passed.")


if __name__ == "__main__":
    main()
