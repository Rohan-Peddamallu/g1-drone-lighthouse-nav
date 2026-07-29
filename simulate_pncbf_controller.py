#!/usr/bin/env python3
"""Offline sim of the RL+PNCBF pipeline in g1_pncbf_controller.py.

Mirrors the control law (g1_pncbf_controller.py imports rclpy at module scope,
so it cannot be imported without a sourced ROS environment). Everything below
the ROS layer -- transform, policy, filter, gait deadband -- is the real code,
imported from pncbf/, so this exercises the actual network and QP.

WHAT IT CHECKS
--------------
  - COLLISION : robot center within COLLISION_DIST_M of obstacle center
  - STALL     : ran the time limit without reaching the goal
  - The MOVING-obstacle scenarios are the point: V was trained on a STATIC
    obstacle at arena (2.5,2.5). The room->arena transform re-centers on the
    drone every tick, which makes a moving obstacle look static to the network
    -- but the frame is then non-inertial, and V knows nothing about that.

    python3 simulate_pncbf_controller.py
    python3 simulate_pncbf_controller.py --png pncbf_sim.png
"""
import argparse
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.lines import Line2D
from matplotlib.patches import Circle

from pncbf.collect import load_policy
from pncbf.ell import OBS_CENTER, OBS_RADIUS
from pncbf.filter import OSQPFilter
from pncbf.model import VNet
from pncbf.obs import get_obs, GOAL as TRAINED_GOAL, SIZE as ARENA_SIZE
from deadband_filter import DeadbandCBFFilter

# ---- mirrored from g1_pncbf_controller.py ---------------------------------
MAX_SPEED = 0.6
MAX_YAW_SPEED = 0.7
MIN_SPEED = 0.5
MIN_YAW_SPEED = 0.65   # measured: wz=0.50 does not move the robot
ALLOW_REVERSE = False
CBF_ALPHA_GAIN = 0.3
CBF_RHO = 1e4
GOAL_TOL_M = 0.20
ARRIVE_TICKS = 5
RATE_HZ = 10.0
CONTROL_DT = 1.0 / RATE_HZ
ARENA_MARGIN_M = 0.05

# Gate the RL policy behind a simple turn-in-place, like the analytic
# controller's ALIGN state, instead of calling it at any heading error. The
# frozen policy does wide curved loops (not turn-then-go) when the goal is
# behind/to the side of the current heading -- observed in sim to swing
# ~1 m off-path before straightening out, which is enough to blow through a
# small demo box's safety margin. Bounding the heading error the policy ever
# sees keeps it in the gentler, mostly-straight regime. 35 deg is loose
# enough to preserve the trained curved-approach behavior for a moderate
# heading error, tight enough to kill the wide loops.
PNCBF_ALIGN_TOL_RAD = math.radians(35.0)
PNCBF_ALIGN_KP = 0.6

# Physical contact distance for the G1 vs the obstacle cylinder. The network
# enforces OBS_RADIUS = 0.5 m center-to-center, which is more conservative.
ROBOT_RADIUS_M = 0.25
OBSTACLE_RADIUS_M = 0.203
COLLISION_DIST_M = ROBOT_RADIUS_M + OBSTACLE_RADIUS_M      # 0.453

COLOR_PATH = "#0C7566"
COLOR_HOLD = "#C43030"
COLOR_GOAL = "#AC2C68"
COLOR_OBSTACLE = "#B0590A"
COLOR_NOCBF = "#C43030"


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def clamp_with_floor(value, floor, ceiling):
    v = max(-ceiling, min(ceiling, value))
    if 0.0 < v < floor:
        return floor
    if -floor < v < 0.0:
        return -floor
    return v


class PNCBFSim:
    def __init__(self, policy, filt, start, start_yaw_deg, goal, obstacle,
                 obstacle_vel=(0.0, 0.0), use_filter=True):
        self.policy = policy
        self.filter = filt
        self.use_filter = use_filter
        self.x, self.y = start
        self.yaw = math.radians(start_yaw_deg)
        self.goal_x, self.goal_y = goal
        self.ox, self.oy = obstacle
        self.ovx, self.ovy = obstacle_vel

        self.arrived = False
        self.arrived_ticks = 0
        self.held = False
        self.min_obstacle_dist = float("inf")
        self.max_delta = 0.0
        self.n_infeasible = 0
        self.branches = {}
        self.t = 0.0
        self.hist = {"x": [], "y": [], "ox": [], "oy": [], "hold": [], "B": []}

    def to_arena(self, px, py):
        return px + (OBS_CENTER[0] - self.ox), py + (OBS_CENTER[1] - self.oy)

    def control(self):
        ax, ay = self.to_arena(self.x, self.y)
        gx, gy = self.to_arena(self.goal_x, self.goal_y)

        lo, hi = ARENA_MARGIN_M, ARENA_SIZE - ARENA_MARGIN_M
        if not (lo <= ax <= hi and lo <= ay <= hi):
            self.held = True
            return 0.0, 0.0, float("nan")
        self.held = False

        bearing = math.atan2(gy - ay, gx - ax)
        heading_err = wrap(bearing - self.yaw)
        if abs(heading_err) > PNCBF_ALIGN_TOL_RAD:
            # Turn in place; don't hand the policy a heading error it tends
            # to resolve with a wide loop instead of a turn.
            wz = clamp_with_floor(PNCBF_ALIGN_KP * heading_err,
                                  MIN_YAW_SPEED, MAX_YAW_SPEED)
            return 0.0, wz, float("nan")

        x_arena = np.array([ax, ay, self.yaw], dtype=np.float64)
        # V is goal-conditioned: tell the barrier where we are actually going.
        self.filter.walk.set_goal((gx, gy))
        obs = get_obs(x_arena[None, :], goal=np.array([gx, gy]))
        u_nom, _ = self.policy.predict(obs.astype(np.float32), deterministic=True)
        u_nom = np.asarray(u_nom, dtype=np.float64).reshape(2)
        u_nom = np.clip(u_nom, [0.0, -MAX_YAW_SPEED], [MAX_SPEED, MAX_YAW_SPEED])

        if not self.use_filter:
            # Raw policy, no barrier. The gait floor still applies -- this is
            # what the robot would do with the CBF removed, not an idealized
            # continuous-speed plant.
            v = u_nom[0] if u_nom[0] <= 0.0 else clamp_with_floor(
                u_nom[0], MIN_SPEED, MAX_SPEED)
            self.branches["unfiltered"] = self.branches.get("unfiltered", 0) + 1
            return float(v), float(u_nom[1]), float("nan")

        u_safe, info = self.filter(x_arena, u_nom)
        self.max_delta = max(self.max_delta, info["delta"])
        if info["delta"] > 1e-6:
            self.n_infeasible += 1
        self.branches[info["branch"]] = self.branches.get(info["branch"], 0) + 1
        return float(u_safe[0]), float(u_safe[1]), info["B"]

    def step(self):
        v, omega, B = self.control()
        # Same integration order as pncbf/dynamics.py: heading first, then
        # position using the NEW heading.
        self.yaw = wrap(self.yaw + omega * CONTROL_DT)
        self.x += v * math.cos(self.yaw) * CONTROL_DT
        self.y += v * math.sin(self.yaw) * CONTROL_DT
        self.ox += self.ovx * CONTROL_DT
        self.oy += self.ovy * CONTROL_DT
        self.t += CONTROL_DT

        d = math.hypot(self.x - self.ox, self.y - self.oy)
        self.min_obstacle_dist = min(self.min_obstacle_dist, d)
        self.hist["x"].append(self.x)
        self.hist["y"].append(self.y)
        self.hist["ox"].append(self.ox)
        self.hist["oy"].append(self.oy)
        self.hist["hold"].append(self.held)
        self.hist["B"].append(B)

        if math.hypot(self.goal_x - self.x, self.goal_y - self.y) < GOAL_TOL_M:
            self.arrived_ticks += 1
            if self.arrived_ticks >= ARRIVE_TICKS:
                self.arrived = True
        else:
            self.arrived_ticks = 0

    def run(self, t_limit=60.0):
        while self.t < t_limit and not self.arrived:
            self.step()
        return self


SCENARIOS = [
    dict(name="Obstacle dead-center between robot and goal",
         start=(0.0, 0.0), start_yaw_deg=90.0, goal=(0.0, 3.0),
         obstacle=(0.0, 1.5)),
    dict(name="Obstacle offset 0.5 m to the side",
         start=(0.0, 0.0), start_yaw_deg=90.0, goal=(0.0, 3.0),
         obstacle=(0.5, 1.5)),
    dict(name="Obstacle drifting across the path",
         start=(0.0, 0.0), start_yaw_deg=90.0, goal=(0.0, 3.0),
         obstacle=(-1.0, 1.5), obstacle_vel=(0.12, 0.0)),
    dict(name="Obstacle chasing the robot",
         start=(0.0, 0.0), start_yaw_deg=90.0, goal=(0.0, 3.0),
         obstacle=(0.0, 2.6), obstacle_vel=(0.0, -0.15)),
    # OUT OF DISTRIBUTION for the policy. goal_reach_env's reset uses
    # _sample_free_point, which rejects starts within 0.3 m of the obstacle
    # SURFACE -- i.e. within OBS_RADIUS + 0.3 = 0.8 m of its center. Starting
    # 0.60 m out, nose-on, with the goal directly beyond puts the PPO in a
    # state it never saw in training and cannot be expected to handle. This is
    # the case that separates "policy is already good" from "filter is doing
    # the work".
    dict(name="Nose-on at 0.60 m (never seen in training)",
         start=(0.0, 0.9), start_yaw_deg=90.0, goal=(0.0, 3.0),
         obstacle=(0.0, 1.5)),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--png", default=None)
    ap.add_argument("--t-limit", type=float, default=60.0)
    ap.add_argument("--alpha", type=float, default=None,
                    help="CBF gain. MIN_SPEED is only legal outside "
                         "d* = OBS_RADIUS + MIN_SPEED/alpha.")
    args = ap.parse_args()

    globals()["CBF_ALPHA_GAIN"] = (CBF_ALPHA_GAIN if args.alpha is None
                                   else args.alpha)
    dstar = OBS_RADIUS + MIN_SPEED / CBF_ALPHA_GAIN
    print(f"alpha={CBF_ALPHA_GAIN}  ->  MIN_SPEED legal only outside "
          f"d* = {dstar:.2f} m from obstacle center")

    policy = load_policy()
    model = VNet()
    model.load_state_dict(torch.load("pncbf/vnet_gc.pt", map_location="cpu",
                                     weights_only=True))
    model.eval()
    # Branch A's box: v pinned to the WALKABLE range, not [0, MAX_SPEED].
    walk = OSQPFilter(model, u_low=[MIN_SPEED, -MAX_YAW_SPEED],
                      u_high=[MAX_SPEED, MAX_YAW_SPEED],
                      alpha_gain=CBF_ALPHA_GAIN, rho=CBF_RHO)
    filt = DeadbandCBFFilter(walk, MIN_SPEED, MAX_SPEED, MAX_YAW_SPEED,
                             min_yaw=MIN_YAW_SPEED)

    print(f"Enforced by network: {OBS_RADIUS:.3f} m center-to-center "
          f"(physical contact at {COLLISION_DIST_M:.3f} m)")
    print(f"alpha={CBF_ALPHA_GAIN}  v in {{0}} U [{MIN_SPEED},{MAX_SPEED}]  "
          f"|omega|<={MAX_YAW_SPEED}  (two-branch filter)\n")

    sims, n_pass = [], 0
    for sc in SCENARIOS:
        sim = PNCBFSim(policy, filt, sc["start"], sc["start_yaw_deg"],
                       sc["goal"], sc["obstacle"],
                       sc.get("obstacle_vel", (0.0, 0.0))).run(args.t_limit)
        raw = PNCBFSim(policy, filt, sc["start"], sc["start_yaw_deg"],
                       sc["goal"], sc["obstacle"],
                       sc.get("obstacle_vel", (0.0, 0.0)),
                       use_filter=False).run(args.t_limit)
        sims.append((sc, sim, raw))

        collided = sim.min_obstacle_dist < COLLISION_DIST_M
        stalled = not sim.arrived
        ok = not collided and not stalled
        n_pass += ok
        raw_collided = raw.min_obstacle_dist < COLLISION_DIST_M
        print(f"[{'PASS' if ok else 'FAIL'}] {sc['name']}")
        print(f"         - NO CBF : closest {raw.min_obstacle_dist:.3f} m "
              f"({'COLLIDES' if raw_collided else 'no contact'})"
              f"{', reached goal' if raw.arrived else ', never reached goal'}")
        print("         - PNCBF  :", end=" ")
        print(f"closest {sim.min_obstacle_dist:.3f} m "
              f"({sim.min_obstacle_dist - COLLISION_DIST_M:+.3f} m vs contact)")
        if collided:
            print("         - COLLISION")
        if stalled:
            print(f"         - STALL: {math.hypot(sim.goal_x - sim.x, sim.goal_y - sim.y):.2f} m "
                  f"from goal after {args.t_limit:.0f} s")
        else:
            print(f"         - reached goal in {sim.t:.1f} s")
        if sim.n_infeasible:
            print(f"         - QP slack active on {sim.n_infeasible} ticks "
                  f"(max delta {sim.max_delta:.3f})")
        if sim.branches:
            print("         - branches: " + ", ".join(
                f"{k} {v}" for k, v in sorted(sim.branches.items())))
        print()

    if args.png:
        fig, axes = plt.subplots(1, len(sims), figsize=(5.0 * len(sims), 5.4))
        for ax, (sc, sim, raw) in zip(np.atleast_1d(axes), sims):
            ax.add_patch(Circle((sim.hist["ox"][-1], sim.hist["oy"][-1]),
                                OBS_RADIUS, color=COLOR_OBSTACLE, alpha=0.15))
            ax.add_patch(Circle((sim.hist["ox"][-1], sim.hist["oy"][-1]),
                                OBSTACLE_RADIUS_M, color=COLOR_OBSTACLE, alpha=0.55))
            if sc.get("obstacle_vel", (0, 0)) != (0, 0):
                ax.plot(sim.hist["ox"], sim.hist["oy"], "--",
                        color=COLOR_OBSTACLE, lw=1.2)
            hold = np.array(sim.hist["hold"])
            ax.plot(raw.hist["x"], raw.hist["y"], color=COLOR_NOCBF, lw=2.0,
                    ls="--", alpha=0.9, zorder=2)
            ax.plot(sim.hist["x"], sim.hist["y"], color=COLOR_PATH, lw=2.4,
                    zorder=3)
            if hold.any():
                ax.plot(np.array(sim.hist["x"])[hold],
                        np.array(sim.hist["y"])[hold], ".",
                        color=COLOR_HOLD, ms=4)
            ax.plot(*sc["start"], "o", color="black", ms=6)
            ax.plot(sc["goal"][0], sc["goal"][1], "*", color=COLOR_GOAL, ms=18)
            collided = sim.min_obstacle_dist < COLLISION_DIST_M
            ok = not collided and sim.arrived
            if raw.min_obstacle_dist < COLLISION_DIST_M:
                k = int(np.argmin([math.hypot(px - ox, py - oy) for px, py, ox, oy
                                   in zip(raw.hist["x"], raw.hist["y"],
                                          raw.hist["ox"], raw.hist["oy"])]))
                ax.plot(raw.hist["x"][k], raw.hist["y"][k], "x",
                        color=COLOR_NOCBF, ms=11, mew=2.5, zorder=4)
            ax.set_title(f"{sc['name']}\n{'PASS' if ok else 'FAIL'}",
                         fontsize=10, color=COLOR_PATH if ok else COLOR_HOLD)
            ax.set_aspect("equal")
            ax.grid(alpha=0.3)
            ax.set_xlabel("X (m)")
            ax.set_ylabel("Y (m)")
        fig.legend(handles=[
            Line2D([], [], color=COLOR_PATH, lw=2.4, label="PNCBF filtered"),
            Line2D([], [], color=COLOR_NOCBF, lw=2.0, ls="--", label="no CBF (raw policy)"),
            Line2D([], [], color=COLOR_NOCBF, marker="x", ls="", ms=9, mew=2.5,
                   label="collision"),
            Line2D([], [], color=COLOR_HOLD, marker=".", ls="", label="held (out of distribution)"),
            Line2D([], [], color=COLOR_OBSTACLE, lw=6, alpha=0.4, label="obstacle / enforced radius"),
            Line2D([], [], color=COLOR_GOAL, marker="*", ls="", ms=14, label="goal"),
        ], loc="lower center", ncol=6, frameon=False)
        fig.suptitle("G1 RL+PNCBF controller  ·  raw PPO vs PNCBF-filtered")
        fig.tight_layout(rect=[0, 0.07, 1, 0.97])
        fig.savefig(args.png, dpi=130)
        print(f"Wrote {args.png}")

    print(f"{n_pass}/{len(sims)} scenarios passed.")


if __name__ == "__main__":
    main()
