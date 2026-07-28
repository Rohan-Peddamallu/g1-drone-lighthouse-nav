#!/usr/bin/env python3
"""Offline simulation of g1_random_walk_demo.py: chains random goals inside
the same room-frame bounds through the analytic CBF controller in
simulate_obstacle_avoidance.py, carrying pose across goals like the real
patrol logic does (arrival -> resample -> keep going).

    python3 simulate_random_walk_demo.py --png random_walk_sim.png --n-goals 15
"""
import argparse
import math
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

import simulate_obstacle_avoidance as soa

# Same bounds as g1_random_walk_demo.py, in Crazyflie room-frame coordinates.
X_MIN, X_MAX = -0.8, 1.2
Y_MIN, Y_MAX = -0.8, 1.4

STATE_COLOR = {"ALIGN": "#4B4FC4", "MARCH": "#0C7566", "HOLD": "#C43030",
               "UNREACHABLE": "#C43030"}


KEEPOUT_BUFFER_M = 0.15
KEEPOUT_RADIUS_M = soa.SAFE_DIST_M + soa.GOAL_TOL_M + KEEPOUT_BUFFER_M
MAX_SAMPLE_ATTEMPTS = 200


def sample_goal(rng, obstacle):
    """Mirrors RandomGoalSampler in g1_random_walk_demo.py: reject-sample
    away from the obstacle's keep-out radius."""
    ox, oy = obstacle
    for _ in range(MAX_SAMPLE_ATTEMPTS):
        gx = rng.uniform(X_MIN, X_MAX)
        gy = rng.uniform(Y_MIN, Y_MAX)
        if math.hypot(gx - ox, gy - oy) >= KEEPOUT_RADIUS_M:
            return gx, gy
    return gx, gy


def run(n_goals, obstacle, seed, limit_s_per_goal, stall_timeout_s):
    rng = random.Random(seed)
    x, y, yaw_deg = 0.0, 0.0, 90.0
    hist = {"t": [], "x": [], "y": [], "state": []}
    goals = []
    t_offset = 0.0
    n_stalled = 0

    for i in range(n_goals):
        gx, gy = sample_goal(rng, obstacle)
        goals.append((gx, gy))

        sim = soa.ObstacleSim((x, y), yaw_deg, (gx, gy), obstacle)
        # Mirrors PATROL_STALL_TIMEOUT_S: give up on an unreachable/stuck
        # goal after the timeout instead of burning the whole time limit.
        sim.run(limit_s=min(limit_s_per_goal, stall_timeout_s))
        if not sim.arrived:
            n_stalled += 1

        hist["t"].extend(t + t_offset for t in sim.hist["t"])
        hist["x"].extend(sim.hist["x"])
        hist["y"].extend(sim.hist["y"])
        hist["state"].extend(sim.hist["state"])
        t_offset += sim.t

        x, y, yaw_deg = sim.x, sim.y, math.degrees(sim.yaw)

    return hist, goals, n_stalled


def plot(hist, goals, obstacle, n_stalled, png):
    fig, ax = plt.subplots(figsize=(7, 7))

    for r, alpha in ((soa.OBSTACLE_SAFETY_M, 0.08), (soa.SAFE_DIST_M, 0.15)):
        ax.add_patch(Circle(obstacle, r, color=soa.COLOR_OBSTACLE, alpha=alpha))
    ax.add_patch(Circle(obstacle, soa.OBSTACLE_RADIUS_M, color=soa.COLOR_OBSTACLE, alpha=0.6))

    ax.add_patch(plt.Rectangle((X_MIN, Y_MIN), X_MAX - X_MIN, Y_MAX - Y_MIN,
                               fill=False, ec="0.5", ls="--", lw=1.2))

    for i in range(1, len(hist["t"])):
        color = STATE_COLOR.get(hist["state"][i], "gray")
        ax.plot(hist["x"][i - 1:i + 1], hist["y"][i - 1:i + 1], color=color, lw=1.8)

    for i, (gx, gy) in enumerate(goals):
        ax.plot(gx, gy, "*", color=soa.COLOR_GOAL, markersize=14, zorder=5)
        ax.annotate(str(i + 1), (gx, gy), fontsize=7, ha="left", va="bottom",
                   xytext=(3, 3), textcoords="offset points")

    ax.plot(hist["x"][0], hist["y"][0], "o", color="black", markersize=7,
           label="start", zorder=6)

    ax.set_xlabel("X (m, Crazyflie room frame)")
    ax.set_ylabel("Y (m, Crazyflie room frame)")
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_title(f"Random-walk demo sim: {len(goals)} goals over "
                 f"{hist['t'][-1]:.0f}s ({n_stalled} timed out)")
    ax.grid(alpha=0.3)
    ax.legend(loc="best", fontsize=8)

    fig.tight_layout()
    fig.savefig(png, dpi=180)
    print(f"Wrote {png}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--png", default="random_walk_sim.png")
    ap.add_argument("--n-goals", type=int, default=15)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--obstacle", nargs=2, type=float, default=[0.2, 0.3],
                    metavar=("OX", "OY"))
    ap.add_argument("--limit-s-per-goal", type=float, default=30.0)
    ap.add_argument("--stall-timeout-s", type=float, default=20.0)
    args = ap.parse_args()

    hist, goals, n_stalled = run(args.n_goals, tuple(args.obstacle), args.seed,
                                 args.limit_s_per_goal, args.stall_timeout_s)
    print(f"{len(goals) - n_stalled}/{len(goals)} goals reached, "
          f"{n_stalled} timed out, total sim time {hist['t'][-1]:.1f} s")
    for i, (gx, gy) in enumerate(goals):
        print(f"  goal {i + 1}: ({gx:+.2f}, {gy:+.2f})")

    plot(hist, goals, tuple(args.obstacle), n_stalled, args.png)


if __name__ == "__main__":
    main()
