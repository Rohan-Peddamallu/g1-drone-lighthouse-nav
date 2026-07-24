#!/usr/bin/env python3
"""Offline simulation of the turn-then-go autopilot in g1_desktop_controller.py.

Runs the ALIGN/DRIVE state machine against a unicycle model of the G1 and writes
a PNG (and optionally an animated GIF) so the run can be inspected afterwards.

The controller here is a copy of G1TurnThenGoAutopilot.control_loop with the ROS
and Crazyflie layers stripped out -- same constants, same gates, same fixed
command magnitudes -- so what you see is what the robot would be commanded.

    python3 simulate_turn_then_go.py 1.9 2.6
    python3 simulate_turn_then_go.py 1.9 2.6 --start -2.2 -0.6 --yaw 0 --gif run.gif

Requires matplotlib:  uv pip install --python .venv/bin/python matplotlib
"""
import argparse
import math

import matplotlib
matplotlib.use("Agg")  # no display needed
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle

CONTROL_DT = 0.1     # 10 Hz control loop, matching create_timer(0.1, ...)
PHYSICS_DT = 0.005   # integrator substep

COLOR_ALIGN = "#4B4FC4"
COLOR_DRIVE = "#0C7566"
COLOR_ROBOT = "#B0590A"
COLOR_GOAL = "#AC2C68"


def wrap(angle_rad):
    return (angle_rad + math.pi) % (2 * math.pi) - math.pi


class TurnThenGoSim:
    def __init__(self, start, start_yaw_deg, goal, walk=0.50, turn=0.70,
                 align_deg=10.0, drift_deg=25.0, goal_tol=0.20, latency_ms=0.0):
        self.x, self.y = start
        self.yaw = math.radians(start_yaw_deg)
        self.goal_x, self.goal_y = goal

        self.walk_speed = walk
        self.turn_speed = turn
        self.align_tolerance_rad = math.radians(align_deg)
        self.drift_tolerance_rad = math.radians(drift_deg)
        self.goal_tolerance_m = goal_tol
        self.latency_s = latency_ms / 1000.0

        self.state = "ALIGN"
        self.live = (0.0, 0.0, 0.0)   # twist the publisher process is streaming
        self.pending = None           # twist in flight during publish latency
        self.t = 0.0
        self.arrived = False

        # recorded history
        self.hist = {"t": [], "x": [], "y": [], "yaw": [], "vx": [], "wz": [],
                     "err": [], "dist": [], "state": []}
        self.transitions = []

    # -- publisher ------------------------------------------------------
    def _publish(self, vx, vy, wz):
        """Mirrors _publish(): only respawns the publisher when the twist changed."""
        target = self.pending[0] if self.pending else self.live
        if (vx, vy, wz) == target:
            return
        if self.latency_s > 0.0:
            self.pending = ((vx, vy, wz), self.t + self.latency_s)
        else:
            self.live = (vx, vy, wz)

    # -- controller -----------------------------------------------------
    def control_loop(self):
        error_room_x = self.goal_x - self.x
        error_room_y = self.goal_y - self.y
        distance_to_goal = math.hypot(error_room_x, error_room_y)

        target_angle_room = math.atan2(error_room_y, error_room_x)
        yaw_error = wrap(target_angle_room - self.yaw)
        self.dist, self.err = distance_to_goal, yaw_error

        if distance_to_goal < self.goal_tolerance_m:
            self._publish(0.0, 0.0, 0.0)
            if not self.arrived:
                self.transitions.append((self.t, "ARRIVED"))
            self.arrived = True
            return

        if self.state == "ALIGN":
            if abs(yaw_error) <= self.align_tolerance_rad:
                # Aimed at the goal. Stop this tick so the spin settles.
                self.state = "DRIVE"
                self.transitions.append((self.t, "DRIVE"))
                self._publish(0.0, 0.0, 0.0)
                return
            self._publish(0.0, 0.0, self.turn_speed if yaw_error > 0 else -self.turn_speed)
            return

        # DRIVE
        if abs(yaw_error) > self.drift_tolerance_rad:
            self.state = "ALIGN"
            self.transitions.append((self.t, "ALIGN"))
            self._publish(0.0, 0.0, 0.0)
            return
        self._publish(self.walk_speed, 0.0, 0.0)

    # -- plant ----------------------------------------------------------
    def integrate(self, dt):
        if self.pending and self.t >= self.pending[1]:
            self.live, self.pending = self.pending[0], None
        vx, vy, wz = self.live
        self.yaw = wrap(self.yaw + wz * dt)
        self.x += (vx * math.cos(self.yaw) - vy * math.sin(self.yaw)) * dt
        self.y += (vx * math.sin(self.yaw) + vy * math.cos(self.yaw)) * dt
        self.t += dt

    def run(self, limit_s=90.0):
        accum = 0.0
        self.dist = math.hypot(self.goal_x - self.x, self.goal_y - self.y)
        self.err = wrap(math.atan2(self.goal_y - self.y, self.goal_x - self.x) - self.yaw)
        while self.t < limit_s:
            accum += PHYSICS_DT
            if accum >= CONTROL_DT:
                accum -= CONTROL_DT
                self.control_loop()
            self.integrate(PHYSICS_DT)
            self._record()
            if self.arrived and self.live == (0.0, 0.0, 0.0):
                return True
        return False

    def _record(self):
        h = self.hist
        h["t"].append(self.t)
        h["x"].append(self.x)
        h["y"].append(self.y)
        h["yaw"].append(self.yaw)
        h["vx"].append(self.live[0])
        h["wz"].append(self.live[2])
        h["err"].append(math.degrees(self.err))
        h["dist"].append(self.dist)
        h["state"].append("ARRIVED" if self.arrived else self.state)


# ----------------------------------------------------------------------
# Plotting
# ----------------------------------------------------------------------
def draw_pose(ax, x, y, yaw, color, arrow_len=0.42, dot=70, alpha=1.0, zorder=5):
    """A dot for position plus an arrow for heading."""
    ax.plot([x], [y], "o", color=color, markersize=math.sqrt(dot), alpha=alpha, zorder=zorder)
    ax.annotate("", xy=(x + arrow_len * math.cos(yaw), y + arrow_len * math.sin(yaw)),
                xytext=(x, y), zorder=zorder,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=1.8, alpha=alpha,
                                shrinkA=0, shrinkB=0))


def plot_run(sim, path, arrow_every_s=0.8):
    h = sim.hist
    fig = plt.figure(figsize=(12, 6.4), dpi=140)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.15, 1], height_ratios=[1, 1],
                          hspace=0.34, wspace=0.16)
    ax = fig.add_subplot(gs[:, 0])
    ax_cmd = fig.add_subplot(gs[0, 1])
    ax_err = fig.add_subplot(gs[1, 1], sharex=ax_cmd)

    # --- trajectory ---
    ax.set_aspect("equal")
    ax.set_title("Room plan  ·  +X right, +Y forward", fontsize=10, loc="left", pad=10)
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.grid(True, color="#D3DAE2", lw=0.7)
    ax.set_axisbelow(True)

    # Path split by phase. ALIGN covers no ground -- the robot is spinning on the
    # spot -- so it is drawn as a fat round cap that reads as a marker, not a line.
    for phase, color, lw, alpha, z in (("ALIGN", COLOR_ALIGN, 9.0, 0.55, 2),
                                       ("DRIVE", COLOR_DRIVE, 2.6, 1.0, 3)):
        xs, ys = [], []
        for i, st in enumerate(h["state"]):
            if st == phase:
                xs.append(h["x"][i])
                ys.append(h["y"][i])
            else:
                xs.append(math.nan)
                ys.append(math.nan)
        ax.plot(xs, ys, color=color, lw=lw, alpha=alpha,
                solid_capstyle="round", zorder=z)

    # heading arrows sampled along the run
    step = max(1, int(arrow_every_s / PHYSICS_DT))
    for i in range(0, len(h["t"]), step):
        draw_pose(ax, h["x"][i], h["y"][i], h["yaw"][i], COLOR_ROBOT,
                  arrow_len=0.3, dot=14, alpha=0.4, zorder=4)

    # goal + arrival radius
    ax.add_patch(Circle((sim.goal_x, sim.goal_y), sim.goal_tolerance_m,
                        fill=False, ec=COLOR_GOAL, ls="--", lw=1.2, zorder=2))
    ax.plot([sim.goal_x], [sim.goal_y], "+", color=COLOR_GOAL, ms=14, mew=2, zorder=6)

    # start and end poses, drawn solid
    draw_pose(ax, h["x"][0], h["y"][0], h["yaw"][0], COLOR_ROBOT, zorder=7)
    draw_pose(ax, h["x"][-1], h["y"][-1], h["yaw"][-1], COLOR_ROBOT, zorder=7)
    ax.annotate("start", (h["x"][0], h["y"][0]), textcoords="offset points",
                xytext=(10, -14), fontsize=8, color=COLOR_ROBOT)
    ax.annotate("end", (h["x"][-1], h["y"][-1]), textcoords="offset points",
                xytext=(10, -14), fontsize=8, color=COLOR_ROBOT)

    ax.legend(handles=[
        Line2D([], [], color=COLOR_ALIGN, lw=9, alpha=0.55, solid_capstyle="round",
               label="ALIGN — spinning in place (no ground covered)"),
        Line2D([], [], color=COLOR_DRIVE, lw=2.6, label="DRIVE — walking straight"),
        Line2D([], [], color=COLOR_GOAL, ls="--", lw=1.2, label="arrival radius"),
    ], loc="best", fontsize=8, framealpha=0.92)

    pad = 0.6
    xs_all = h["x"] + [sim.goal_x]
    ys_all = h["y"] + [sim.goal_y]
    ax.set_xlim(min(xs_all) - pad, max(xs_all) + pad)
    ax.set_ylim(min(ys_all) - pad, max(ys_all) + pad)

    # --- commanded twist ---
    ax_cmd.set_title("Commanded twist", fontsize=10, loc="left", pad=8)
    ax_cmd.plot(h["t"], h["vx"], color=COLOR_ROBOT, lw=1.6, label="vx (m/s)")
    ax_cmd.plot(h["t"], h["wz"], color=COLOR_ALIGN, lw=1.6, label="wz (rad/s)")
    ax_cmd.axhline(0, color="#C6D0DA", lw=0.8)
    ax_cmd.legend(fontsize=8, ncol=2, loc="upper right")
    ax_cmd.grid(True, color="#E3E8ED", lw=0.7)
    ax_cmd.set_axisbelow(True)

    # --- heading error ---
    ax_err.set_title("Yaw error", fontsize=10, loc="left", pad=8)
    ax_err.plot(h["t"], h["err"], color="#5C6A79", lw=1.6)
    ax_err.axhline(0, color="#C6D0DA", lw=0.8)
    for sign in (1, -1):
        ax_err.axhline(sign * math.degrees(sim.align_tolerance_rad),
                       color=COLOR_DRIVE, ls=":", lw=1.1)
        ax_err.axhline(sign * math.degrees(sim.drift_tolerance_rad),
                       color=COLOR_ALIGN, ls=":", lw=1.1)
    ax_err.set_ylabel("degrees")
    ax_err.set_xlabel("time (s)")
    ax_err.grid(True, color="#E3E8ED", lw=0.7)
    ax_err.set_axisbelow(True)
    ax_err.annotate("align window", (h["t"][-1], math.degrees(sim.align_tolerance_rad)),
                    fontsize=7, color=COLOR_DRIVE, ha="right", va="bottom")
    ax_err.annotate("drift limit", (h["t"][-1], math.degrees(sim.drift_tolerance_rad)),
                    fontsize=7, color=COLOR_ALIGN, ha="right", va="bottom")

    # phase transitions marked on both traces
    for t_at, name in sim.transitions:
        for a in (ax_cmd, ax_err):
            a.axvline(t_at, color="#8695A5", lw=0.7, ls="--", alpha=0.7)

    miss = math.hypot(sim.goal_x - sim.x, sim.goal_y - sim.y)
    fig.suptitle(
        f"Turn-then-go  ·  goal ({sim.goal_x:.2f}, {sim.goal_y:.2f}) m  ·  "
        f"{'reached' if sim.arrived else 'TIMED OUT'} in {sim.t:.1f} s  ·  "
        f"final miss {miss:.3f} m  ·  walk {sim.walk_speed:.2f} m/s, turn {sim.turn_speed:.2f} rad/s",
        fontsize=11, x=0.012, ha="left")
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def animate_run(sim, path, fps=20):
    from matplotlib.animation import FuncAnimation, PillowWriter

    h = sim.hist
    stride = max(1, int((1.0 / fps) / PHYSICS_DT))
    frames = list(range(0, len(h["t"]), stride))

    fig, ax = plt.subplots(figsize=(7, 6), dpi=110)
    ax.set_aspect("equal")
    ax.grid(True, color="#D3DAE2", lw=0.7)
    ax.set_axisbelow(True)
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    pad = 0.6
    ax.set_xlim(min(h["x"] + [sim.goal_x]) - pad, max(h["x"] + [sim.goal_x]) + pad)
    ax.set_ylim(min(h["y"] + [sim.goal_y]) - pad, max(h["y"] + [sim.goal_y]) + pad)

    ax.add_patch(Circle((sim.goal_x, sim.goal_y), sim.goal_tolerance_m,
                        fill=False, ec=COLOR_GOAL, ls="--", lw=1.2))
    ax.plot([sim.goal_x], [sim.goal_y], "+", color=COLOR_GOAL, ms=14, mew=2)

    trail, = ax.plot([], [], color=COLOR_ROBOT, lw=1.8, alpha=0.35)
    dot, = ax.plot([], [], "o", color=COLOR_ROBOT, ms=10)
    arrow = ax.annotate("", xy=(0, 0), xytext=(0, 0),
                        arrowprops=dict(arrowstyle="-|>", color=COLOR_ROBOT, lw=2,
                                        shrinkA=0, shrinkB=0))
    label = ax.set_title("", fontsize=10, loc="left")

    def update(i):
        trail.set_data(h["x"][:i + 1], h["y"][:i + 1])
        dot.set_data([h["x"][i]], [h["y"][i]])
        x, y, yaw = h["x"][i], h["y"][i], h["yaw"][i]
        arrow.set_position((x, y))
        arrow.xy = (x + 0.45 * math.cos(yaw), y + 0.45 * math.sin(yaw))
        label.set_text(f"t={h['t'][i]:5.1f}s   {h['state'][i]:<7s} "
                       f"dist={h['dist'][i]:.2f}m  err={h['err'][i]:+.1f}°  "
                       f"vx={h['vx'][i]:+.2f}  wz={h['wz'][i]:+.2f}")
        return trail, dot, arrow, label

    anim = FuncAnimation(fig, update, frames=frames, interval=1000 / fps, blit=False)
    anim.save(path, writer=PillowWriter(fps=fps))
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("goal_x", type=float)
    p.add_argument("goal_y", type=float)
    p.add_argument("--start", nargs=2, type=float, default=[-2.2, -0.6], metavar=("X", "Y"))
    p.add_argument("--yaw", type=float, default=0.0, help="start heading, degrees")
    p.add_argument("--walk", type=float, default=0.50, help="m/s")
    p.add_argument("--turn", type=float, default=0.70, help="rad/s")
    p.add_argument("--align", type=float, default=10.0, help="align window, degrees")
    p.add_argument("--drift", type=float, default=25.0, help="drift limit, degrees")
    p.add_argument("--goal-tol", type=float, default=0.20, help="arrival radius, m")
    p.add_argument("--latency", type=float, default=0.0,
                   help="ros2 topic pub spawn delay, ms")
    p.add_argument("-o", "--out", default="turn_then_go_sim.png")
    p.add_argument("--gif", metavar="PATH", help="also write an animated GIF")
    args = p.parse_args()

    sim = TurnThenGoSim(tuple(args.start), args.yaw, (args.goal_x, args.goal_y),
                        walk=args.walk, turn=args.turn, align_deg=args.align,
                        drift_deg=args.drift, goal_tol=args.goal_tol,
                        latency_ms=args.latency)
    reached = sim.run()

    miss = math.hypot(sim.goal_x - sim.x, sim.goal_y - sim.y)
    print(f"start   ({args.start[0]:+.2f}, {args.start[1]:+.2f}) m @ {args.yaw:+.1f}°")
    print(f"goal    ({sim.goal_x:+.2f}, {sim.goal_y:+.2f}) m")
    print(f"result  {'REACHED' if reached else 'TIMED OUT'} at t={sim.t:.1f}s, "
          f"final ({sim.x:+.3f}, {sim.y:+.3f}), miss {miss:.3f} m")
    print("phases  " + "  ".join(f"{t:.1f}s→{n}" for t, n in sim.transitions))

    plot_run(sim, args.out)
    print(f"wrote   {args.out}")
    if args.gif:
        animate_run(sim, args.gif)
        print(f"wrote   {args.gif}")


if __name__ == "__main__":
    main()
