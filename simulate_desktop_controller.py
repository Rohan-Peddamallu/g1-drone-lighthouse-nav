#!/usr/bin/env python3
"""Offline simulation of the ALIGN/MARCH proportional controller in
g1_desktop_controller.py (G1OrientedAutopilot.control_loop), as it currently
stands after the yaw-offset and vx-sign fixes:

    - adjusted_yaw = yaw directly (no -90 deg offset)
    - ALIGN phase (|yaw_error| > 0.17 rad): wz = clamp(yaw_error * kp_angular, +-max_yaw_speed),
      floored to +-min_command_threshold
    - MARCH phase: vx = clamp(distance_to_goal * kp_linear, +-max_speed),
      floored to +-min_command_threshold
    - goal reached when distance_to_goal < 0.05 m

Same constants as the live node (kp_linear=0.3, kp_angular=0.6, max_speed=0.80,
max_yaw_speed=0.70, min_command_threshold=0.5), run against a unicycle model.

Also models, opt-in via --orphan-bug-prob, the real subprocess bug we hit on hardware:
Popen(shell=True).terminate() doesn't reliably kill the actual `ros2 topic pub` child
(bash may fork it instead of exec-replacing itself with it), so the old republishing
process can survive as an orphan, still streaming its last command at 10 Hz forever --
even after a new (e.g. zero-velocity, post-arrival) publisher is also streaming. The
simulation never auto-stops itself once the goal is reached -- exactly like the real
node, which only cancels its control_loop() timer (control_frozen) and keeps running
otherwise -- so use --post-arrival-s to control how long past arrival to keep watching.

    python3 simulate_desktop_controller.py 0.6 0.7
    python3 simulate_desktop_controller.py 0.6 0.7 --start 0.5 0.02 --yaw 90 --gif run.gif
    python3 simulate_desktop_controller.py 0.6 0.7 --start 0.5 0.02 --yaw 90 \\
        --orphan-bug-prob 1.0 --post-arrival-s 5 --gif stuck.gif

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
COLOR_MARCH = "#0C7566"
COLOR_ARRIVED = "#C43030"  # loud red: any path drawn in this color is unwanted post-arrival motion
COLOR_ROBOT = "#B0590A"
COLOR_GOAL = "#AC2C68"


def wrap(angle_rad):
    return (angle_rad + math.pi) % (2 * math.pi) - math.pi


class DesktopControllerSim:
    def __init__(self, start, start_yaw_deg, goal,
                 kp_linear=0.3, kp_angular=0.6, max_speed=0.80, max_yaw_speed=0.70,
                 min_command_threshold=0.5, align_rad=0.17, goal_tol=0.05, latency_ms=0.0,
                 orphan_bug_prob=0.0, seed=None, architecture="old"):
        # "old"  = subprocess.Popen(shell=True) per command change, terminate() may fail
        #          to kill the actual ros2 topic pub child -> orphan_bug_prob applies.
        # "new"  = current code: one persistent rclpy publisher + one timer that always
        #          streams self.command. There is no process to spawn or kill, so no
        #          orphan can ever exist -- orphan_bug_prob is ignored entirely.
        self.architecture = architecture
        self.x, self.y = start
        self.yaw = math.radians(start_yaw_deg)
        self.goal_x, self.goal_y = goal

        self.kp_linear = kp_linear
        self.kp_angular = kp_angular
        self.max_speed = max_speed
        self.max_yaw_speed = max_yaw_speed
        self.min_command_threshold = min_command_threshold
        self.align_tolerance_rad = align_rad
        self.goal_tolerance_m = goal_tol
        self.latency_s = latency_ms / 1000.0

        # Models the real bug: Popen(shell=True).terminate() doesn't reliably kill the
        # actual `ros2 topic pub` child it spawned (bash may fork instead of exec it),
        # so the old republishing process can survive as an orphan, still streaming its
        # stale command at 10 Hz alongside whatever the new one is streaming. Each control
        # tick, whichever process's message lands last on the wire "wins" -- modeled here
        # as a uniform random pick among all still-alive streams.
        self.orphan_bug_prob = orphan_bug_prob
        self.orphans = []  # stale (vx, vy, wz) commands still being republished forever
        self.rng = __import__("random").Random(seed)

        self.state = "ALIGN"
        self.live = (0.0, 0.0, 0.0)   # twist actually reaching the plant this tick
        self.pending = None           # twist in flight during publish latency
        self.last_cmd = (0.0, 0.0, 0.0)  # mirrors last_vx/last_vy/last_wz
        self.t = 0.0
        self.arrived = False
        self.control_frozen = False   # mirrors self.timer.cancel() -- no more control_loop() calls

        self.hist = {"t": [], "x": [], "y": [], "yaw": [], "vx": [], "wz": [],
                     "err": [], "dist": [], "state": []}
        self.transitions = []

    # -- publisher (mirrors: only respawn when the twist changed) -------
    def _publish(self, vx, vy, wz):
        if (vx, vy, wz) == self.last_cmd:
            return
        old_cmd = self.last_cmd
        # Only the "old" (subprocess-per-change) architecture can ever orphan a stream --
        # the "new" architecture has a single publisher timer with nothing to kill.
        if self.architecture == "old" and old_cmd != (0.0, 0.0, 0.0) \
                and self.rng.random() < self.orphan_bug_prob:
            self.orphans.append(old_cmd)
        self.last_cmd = (vx, vy, wz)
        if self.latency_s > 0.0:
            self.pending = ((vx, vy, wz), self.t + self.latency_s)

    def _resolve_live(self):
        """Pick which stream 'wins' the wire this control tick: the current command,
        or -- if the kill-on-change bug fired earlier -- one of the surviving orphans.
        Under the "new" architecture self.orphans is always empty, so this collapses
        to just self.last_cmd -- there is nothing else that could be on the wire."""
        candidates = [self.last_cmd] + self.orphans
        self.live = self.rng.choice(candidates) if len(candidates) > 1 else self.last_cmd

    # -- controller: direct port of control_loop() -----------------------
    def control_loop(self):
        error_room_x = self.goal_x - self.x
        error_room_y = self.goal_y - self.y
        distance_to_goal = math.hypot(error_room_x, error_room_y)
        self.dist = distance_to_goal

        if distance_to_goal < self.goal_tolerance_m:
            if not self.arrived:
                self.transitions.append((self.t, "ARRIVED"))
            self.arrived = True
            self.state = "ARRIVED"
            self._publish(0.0, 0.0, 0.0)
            # Mirrors self.timer.cancel(): no more control_loop() calls after this --
            # the process itself does NOT exit, it just stops making new decisions.
            self.control_frozen = True
            return

        adjusted_yaw = self.yaw  # matches: adjusted_yaw = yaw (no -90 offset)
        target_angle_room = math.atan2(error_room_y, error_room_x)
        yaw_error = wrap(target_angle_room - adjusted_yaw)
        self.err = yaw_error

        if abs(yaw_error) > self.align_tolerance_rad:
            if self.state != "ALIGN":
                self.transitions.append((self.t, "ALIGN"))
            self.state = "ALIGN"

            raw_wz = yaw_error * self.kp_angular
            wz = max(min(raw_wz, self.max_yaw_speed), -self.max_yaw_speed)
            if -self.min_command_threshold < wz < 0.0:
                wz = -self.min_command_threshold
            if 0.0 < wz < self.min_command_threshold:
                wz = self.min_command_threshold
            wz = round(wz, 2)
            self._publish(0.0, 0.0, wz)
        else:
            if self.state != "MARCH":
                self.transitions.append((self.t, "MARCH"))
            self.state = "MARCH"

            raw_vx = distance_to_goal * self.kp_linear
            vx = max(min(raw_vx, self.max_speed), -self.max_speed)
            if -self.min_command_threshold < vx < 0.0:
                vx = -self.min_command_threshold
            if 0.0 < vx < self.min_command_threshold:
                vx = self.min_command_threshold
            vx = round(vx, 2)
            self._publish(vx, 0.0, 0.0)

    # -- plant ------------------------------------------------------------
    def integrate(self, dt):
        if self.pending and self.t >= self.pending[1]:
            self.last_cmd, self.pending = self.pending[0], None
            self._resolve_live()
        vx, vy, wz = self.live
        self.yaw = wrap(self.yaw + wz * dt)
        self.x += (vx * math.cos(self.yaw) - vy * math.sin(self.yaw)) * dt
        self.y += (vx * math.sin(self.yaw) + vy * math.cos(self.yaw)) * dt
        self.t += dt

    def run(self, limit_s=90.0, post_arrival_s=None):
        """Keeps simulating past arrival instead of auto-stopping -- matching that
        g1_desktop_controller.py never exits the process on its own; only its
        control_loop() timer gets cancelled. Pass post_arrival_s to bound how long
        past arrival to keep watching (None = run the full limit_s)."""
        accum = 0.0
        arrived_at = None
        self.dist = math.hypot(self.goal_x - self.x, self.goal_y - self.y)
        self.err = wrap(math.atan2(self.goal_y - self.y, self.goal_x - self.x) - self.yaw)
        while self.t < limit_s:
            accum += PHYSICS_DT
            if accum >= CONTROL_DT:
                accum -= CONTROL_DT
                if not self.control_frozen:
                    self.control_loop()
                self._resolve_live()
                if self.arrived and arrived_at is None:
                    arrived_at = self.t
            self.integrate(PHYSICS_DT)
            self._record()
            if post_arrival_s is not None and arrived_at is not None \
                    and self.t >= arrived_at + post_arrival_s:
                break
        return self.arrived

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
        h["state"].append(self.state)


# ----------------------------------------------------------------------
def draw_pose(ax, x, y, yaw, color, arrow_len=0.42, dot=70, alpha=1.0, zorder=5):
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

    ax.set_aspect("equal")
    ax.set_title("Room plan  ·  +X right, +Y forward", fontsize=10, loc="left", pad=10)
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.grid(True, color="#D3DAE2", lw=0.7)
    ax.set_axisbelow(True)

    for phase, color, lw, alpha, z in (("ALIGN", COLOR_ALIGN, 9.0, 0.55, 2),
                                       ("MARCH", COLOR_MARCH, 2.6, 1.0, 3),
                                       ("ARRIVED", COLOR_ARRIVED, 3.2, 1.0, 4)):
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

    step = max(1, int(arrow_every_s / PHYSICS_DT))
    for i in range(0, len(h["t"]), step):
        draw_pose(ax, h["x"][i], h["y"][i], h["yaw"][i], COLOR_ROBOT,
                  arrow_len=0.3, dot=14, alpha=0.4, zorder=4)

    ax.add_patch(Circle((sim.goal_x, sim.goal_y), sim.goal_tolerance_m,
                        fill=False, ec=COLOR_GOAL, ls="--", lw=1.2, zorder=2))
    ax.plot([sim.goal_x], [sim.goal_y], "+", color=COLOR_GOAL, ms=14, mew=2, zorder=6)

    draw_pose(ax, h["x"][0], h["y"][0], h["yaw"][0], COLOR_ROBOT, zorder=7)
    draw_pose(ax, h["x"][-1], h["y"][-1], h["yaw"][-1], COLOR_ROBOT, zorder=7)
    ax.annotate("start", (h["x"][0], h["y"][0]), textcoords="offset points",
                xytext=(10, -14), fontsize=8, color=COLOR_ROBOT)
    ax.annotate("end", (h["x"][-1], h["y"][-1]), textcoords="offset points",
                xytext=(10, -14), fontsize=8, color=COLOR_ROBOT)

    ax.legend(handles=[
        Line2D([], [], color=COLOR_ALIGN, lw=9, alpha=0.55, solid_capstyle="round",
               label="ALIGN — spinning in place"),
        Line2D([], [], color=COLOR_MARCH, lw=2.6, label="MARCH — walking straight"),
        Line2D([], [], color=COLOR_ARRIVED, lw=3.2, label="ARRIVED — moved after goal reached!"),
        Line2D([], [], color=COLOR_GOAL, ls="--", lw=1.2, label="arrival radius"),
    ], loc="best", fontsize=8, framealpha=0.92)

    pad = 0.6
    xs_all = h["x"] + [sim.goal_x]
    ys_all = h["y"] + [sim.goal_y]
    ax.set_xlim(min(xs_all) - pad, max(xs_all) + pad)
    ax.set_ylim(min(ys_all) - pad, max(ys_all) + pad)

    ax_cmd.set_title("Commanded twist", fontsize=10, loc="left", pad=8)
    ax_cmd.plot(h["t"], h["vx"], color=COLOR_ROBOT, lw=1.6, label="vx (m/s)")
    ax_cmd.plot(h["t"], h["wz"], color=COLOR_ALIGN, lw=1.6, label="wz (rad/s)")
    ax_cmd.axhline(0, color="#C6D0DA", lw=0.8)
    ax_cmd.legend(fontsize=8, ncol=2, loc="upper right")
    ax_cmd.grid(True, color="#E3E8ED", lw=0.7)
    ax_cmd.set_axisbelow(True)

    ax_err.set_title("Yaw error", fontsize=10, loc="left", pad=8)
    ax_err.plot(h["t"], h["err"], color="#5C6A79", lw=1.6)
    ax_err.axhline(0, color="#C6D0DA", lw=0.8)
    for sign in (1, -1):
        ax_err.axhline(sign * math.degrees(sim.align_tolerance_rad),
                       color=COLOR_MARCH, ls=":", lw=1.1)
    ax_err.set_ylabel("degrees")
    ax_err.set_xlabel("time (s)")
    ax_err.grid(True, color="#E3E8ED", lw=0.7)
    ax_err.set_axisbelow(True)
    ax_err.annotate("align window", (h["t"][-1], math.degrees(sim.align_tolerance_rad)),
                    fontsize=7, color=COLOR_MARCH, ha="right", va="bottom")

    for t_at, name in sim.transitions:
        for a in (ax_cmd, ax_err):
            a.axvline(t_at, color="#8695A5", lw=0.7, ls="--", alpha=0.7)

    miss = math.hypot(sim.goal_x - sim.x, sim.goal_y - sim.y)
    fig.suptitle(
        f"g1_desktop_controller.py (P-control)  ·  goal ({sim.goal_x:.2f}, {sim.goal_y:.2f}) m  ·  "
        f"{'reached' if sim.arrived else 'TIMED OUT'} in {sim.t:.1f} s  ·  "
        f"final miss {miss:.3f} m  ·  kp_lin {sim.kp_linear}, kp_ang {sim.kp_angular}, "
        f"floor {sim.min_command_threshold}",
        fontsize=10.5, x=0.012, ha="left")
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
    p.add_argument("--start", nargs=2, type=float, default=[0.5, 0.02], metavar=("X", "Y"))
    p.add_argument("--yaw", type=float, default=90.0, help="start heading, degrees")
    p.add_argument("--kp-linear", type=float, default=0.3)
    p.add_argument("--kp-angular", type=float, default=0.6)
    p.add_argument("--max-speed", type=float, default=0.80)
    p.add_argument("--max-yaw-speed", type=float, default=0.70)
    p.add_argument("--min-command", type=float, default=0.5, help="min_command_threshold")
    p.add_argument("--align", type=float, default=0.17, help="align window, radians")
    p.add_argument("--goal-tol", type=float, default=0.05, help="arrival radius, m")
    p.add_argument("--latency", type=float, default=0.0,
                   help="ros2 topic pub spawn delay, ms")
    p.add_argument("--orphan-bug-prob", type=float, default=0.0,
                   help="chance [0-1] that terminate() fails to kill the old "
                        "ros2 topic pub process on each command change, leaving it "
                        "as an orphan still streaming its stale command forever")
    p.add_argument("--post-arrival-s", type=float, default=5.0,
                   help="keep simulating this many seconds AFTER the goal is reached "
                        "(the sim never auto-stops on arrival, matching the real node) "
                        "-- pass a larger value or --duration to watch longer")
    p.add_argument("--duration", type=float, default=90.0,
                   help="hard cap on total simulated time, seconds")
    p.add_argument("--seed", type=int, default=None, help="RNG seed for --orphan-bug-prob")
    p.add_argument("--architecture", choices=["old", "new"], default="old",
                   help="'old' = subprocess.Popen(shell=True) per command change "
                        "(orphan_bug_prob applies); 'new' = current code's single "
                        "persistent rclpy publisher (structurally immune, no process "
                        "to orphan -- orphan_bug_prob is ignored)")
    p.add_argument("-o", "--out", default="desktop_controller_sim.png")
    p.add_argument("--gif", metavar="PATH", help="also write an animated GIF")
    args = p.parse_args()

    sim = DesktopControllerSim(
        tuple(args.start), args.yaw, (args.goal_x, args.goal_y),
        kp_linear=args.kp_linear, kp_angular=args.kp_angular,
        max_speed=args.max_speed, max_yaw_speed=args.max_yaw_speed,
        min_command_threshold=args.min_command, align_rad=args.align,
        goal_tol=args.goal_tol, latency_ms=args.latency,
        orphan_bug_prob=args.orphan_bug_prob, seed=args.seed,
        architecture=args.architecture)
    reached = sim.run(limit_s=args.duration, post_arrival_s=args.post_arrival_s)

    miss = math.hypot(sim.goal_x - sim.x, sim.goal_y - sim.y)
    print(f"start   ({args.start[0]:+.2f}, {args.start[1]:+.2f}) m @ {args.yaw:+.1f}°")
    print(f"goal    ({sim.goal_x:+.2f}, {sim.goal_y:+.2f}) m")
    print(f"result  {'REACHED' if reached else 'TIMED OUT'} at t={sim.t:.1f}s, "
          f"final ({sim.x:+.3f}, {sim.y:+.3f}), miss {miss:.3f} m")
    print("phases  " + "  ".join(f"{t:.1f}s→{n}" for t, n in sim.transitions))

    if reached:
        arrived_at = next(t for t, n in sim.transitions if n == "ARRIVED")
        h = sim.hist
        post = [(t, x, y) for t, x, y in zip(h["t"], h["x"], h["y"]) if t >= arrived_at]
        drift = math.hypot(post[-1][1] - post[0][1], post[-1][2] - post[0][2])
        moved_ticks = sum(1 for i in range(len(post)) if i > 0 and
                           (post[i][1], post[i][2]) != (post[i - 1][1], post[i - 1][2]))
        print(f"post-arrival drift: {drift:.3f} m over {sim.t - arrived_at:.1f}s "
              f"({'ROBOT KEPT MOVING' if drift > 0.01 else 'stayed put'})")

    plot_run(sim, args.out)
    print(f"wrote   {args.out}")
    if args.gif:
        animate_run(sim, args.gif)
        print(f"wrote   {args.gif}")


if __name__ == "__main__":
    main()
