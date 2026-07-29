#!/usr/bin/env python3
"""Offline simulation of g1_random_walk_demo_pncbf.py: chains random goals
inside the same room-frame bounds through the REAL PPO policy + learned PNCBF
filter (via PNCBFSim from simulate_pncbf_controller.py), carrying pose across
goals the same way the real patrol logic does (arrival -> resample -> keep
going).

    python3 simulate_random_walk_demo_pncbf.py --png random_walk_pncbf_sim.png --n-goals 15
"""
import argparse
import math
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Circle

import simulate_pncbf_controller as spc
from pncbf.ell import OBS_RADIUS

# Same bounds as g1_random_walk_demo_pncbf.py, in Crazyflie room-frame coords.
X_MIN, X_MAX = -0.8, 1.2
Y_MIN, Y_MAX = -0.8, 1.4

KEEPOUT_BUFFER_M = 0.15
KEEPOUT_RADIUS_M = OBS_RADIUS + spc.GOAL_TOL_M + KEEPOUT_BUFFER_M
MAX_SAMPLE_ATTEMPTS = 200

# Mirrors g1_random_walk_demo_pncbf.py's ROOM_BOUNDS / g1_pncbf_controller.py's
# room_bounds hard hold: stop the sim robot (and keep it stopped for every
# later goal, same as the real controller) the instant it strays past the
# sampled box plus this margin -- not the much looser, and much later,
# arena-in-distribution check.
ROOM_BOUND_MARGIN_M = 0.5
ROOM_BOUNDS = (X_MIN - ROOM_BOUND_MARGIN_M, X_MAX + ROOM_BOUND_MARGIN_M,
              Y_MIN - ROOM_BOUND_MARGIN_M, Y_MAX + ROOM_BOUND_MARGIN_M)


def in_room_bounds(x, y):
    x_min, x_max, y_min, y_max = ROOM_BOUNDS
    return x_min <= x <= x_max and y_min <= y <= y_max

STATE_COLOR_ARRIVED = "#0C7566"
STATE_COLOR_STALLED = "#C43030"


def sample_goal(rng, obstacle):
    ox, oy = obstacle
    for _ in range(MAX_SAMPLE_ATTEMPTS):
        gx = rng.uniform(X_MIN, X_MAX)
        gy = rng.uniform(Y_MIN, Y_MAX)
        if math.hypot(gx - ox, gy - oy) >= KEEPOUT_RADIUS_M:
            return gx, gy
    return gx, gy


def run(n_goals, obstacle, seed, limit_s_per_goal, stall_timeout_s):
    print("Loading PPO policy and PNCBF ...")
    policy = spc.load_policy()
    model = spc.VNet()
    model.load_state_dict(torch.load("pncbf/vnet_gc.pt", map_location="cpu",
                                     weights_only=True))
    model.eval()
    walk = spc.OSQPFilter(model, u_low=[spc.MIN_SPEED, -spc.MAX_YAW_SPEED],
                          u_high=[spc.MAX_SPEED, spc.MAX_YAW_SPEED],
                          alpha_gain=spc.CBF_ALPHA_GAIN, rho=spc.CBF_RHO)
    filt = spc.DeadbandCBFFilter(walk, spc.MIN_SPEED, spc.MAX_SPEED,
                                 spc.MAX_YAW_SPEED, min_yaw=spc.MIN_YAW_SPEED)

    rng = random.Random(seed)
    x, y, yaw_deg = 0.0, 0.0, 90.0
    hist = {"t": [], "x": [], "y": []}
    goals, arrived_flags = [], []
    t_offset = 0.0
    n_stalled = 0
    n_bound_tripped = 0
    tripped = False  # once the room bound trips, the real robot never
                     # recovers on its own -- every later goal holds instantly

    for i in range(n_goals):
        gx, gy = sample_goal(rng, obstacle)
        goals.append((gx, gy))

        if tripped:
            # Mirrors the real controller: already outside the safety bound,
            # so it holds at (x, y) forever -- no motion, no new samples.
            arrived_flags.append(False)
            n_stalled += 1
            hist["t"].append(t_offset)
            hist["x"].append(x)
            hist["y"].append(y)
            print(f"  goal {i + 1}: ({gx:+.2f}, {gy:+.2f}) -> HELD (room bound "
                  f"already tripped at ({x:.2f}, {y:.2f}))")
            continue

        sim = spc.PNCBFSim(policy, filt, (x, y), yaw_deg, (gx, gy), obstacle,
                           use_filter=True)
        limit_s = min(limit_s_per_goal, stall_timeout_s)
        bound_trip = None
        while sim.t < limit_s and not sim.arrived:
            sim.step()
            if not in_room_bounds(sim.x, sim.y):
                bound_trip = (sim.t, sim.x, sim.y)
                tripped = True
                break

        arrived_flags.append(sim.arrived)
        if not sim.arrived:
            n_stalled += 1
        if bound_trip:
            n_bound_tripped += 1

        hist["t"].extend(t + t_offset for t in np.arange(len(sim.hist["x"])) * spc.CONTROL_DT)
        hist["x"].extend(sim.hist["x"])
        hist["y"].extend(sim.hist["y"])
        t_offset += sim.t

        x, y, yaw_deg = sim.x, sim.y, math.degrees(sim.yaw)
        status = "reached" if sim.arrived else ("BOUND HELD" if bound_trip else "STALLED")
        print(f"  goal {i + 1}: ({gx:+.2f}, {gy:+.2f}) -> {status} in {sim.t:.1f}s, "
              f"min clearance {sim.min_obstacle_dist:.3f} m"
              + (f", tripped at t={bound_trip[0]:.1f}s pos=({bound_trip[1]:.2f}, "
                 f"{bound_trip[2]:.2f})" if bound_trip else ""))

    return hist, goals, arrived_flags, n_stalled, n_bound_tripped


def plot(hist, goals, arrived_flags, obstacle, n_stalled, png):
    fig, ax = plt.subplots(figsize=(7, 7))

    ax.add_patch(Circle(obstacle, OBS_RADIUS, color=spc.COLOR_OBSTACLE, alpha=0.15))
    ax.add_patch(Circle(obstacle, 0.203, color=spc.COLOR_OBSTACLE, alpha=0.6))
    ax.add_patch(plt.Rectangle((X_MIN, Y_MIN), X_MAX - X_MIN, Y_MAX - Y_MIN,
                               fill=False, ec="0.5", ls="--", lw=1.2, label="sample box"))
    rb_x0, rb_x1, rb_y0, rb_y1 = ROOM_BOUNDS
    ax.add_patch(plt.Rectangle((rb_x0, rb_y0), rb_x1 - rb_x0, rb_y1 - rb_y0,
                               fill=False, ec="#C43030", ls=":", lw=1.4,
                               label="hard safety bound"))

    ax.plot(hist["x"], hist["y"], color=spc.COLOR_PATH, lw=1.8)

    for i, ((gx, gy), arrived) in enumerate(zip(goals, arrived_flags)):
        color = STATE_COLOR_ARRIVED if arrived else STATE_COLOR_STALLED
        ax.plot(gx, gy, "*", color=color, markersize=14, zorder=5)
        ax.annotate(str(i + 1), (gx, gy), fontsize=7, ha="left", va="bottom",
                   xytext=(3, 3), textcoords="offset points")

    ax.plot(hist["x"][0], hist["y"][0], "o", color="black", markersize=7,
           label="start", zorder=6)

    ax.set_xlabel("X (m, Crazyflie room frame)")
    ax.set_ylabel("Y (m, Crazyflie room frame)")
    ax.set_aspect("equal", adjustable="datalim")
    n = len(goals)
    ax.set_title(f"PNCBF random-walk demo sim: {n} goals over "
                 f"{hist['t'][-1]:.0f}s ({n_stalled}/{n} timed out)")
    ax.grid(alpha=0.3)
    ax.legend(loc="best", fontsize=8)

    fig.tight_layout()
    fig.savefig(png, dpi=180)
    print(f"Wrote {png}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--png", default="random_walk_pncbf_sim.png")
    ap.add_argument("--n-goals", type=int, default=15)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--obstacle", nargs=2, type=float, default=[0.5, 0.25],
                    metavar=("OX", "OY"))
    ap.add_argument("--limit-s-per-goal", type=float, default=30.0)
    ap.add_argument("--stall-timeout-s", type=float, default=20.0)
    args = ap.parse_args()

    hist, goals, arrived_flags, n_stalled, n_bound_tripped = run(
        args.n_goals, tuple(args.obstacle), args.seed,
        args.limit_s_per_goal, args.stall_timeout_s)
    print(f"{len(goals) - n_stalled}/{len(goals)} goals reached, "
          f"{n_stalled} not reached ({n_bound_tripped} due to the room-bound "
          f"safety hold), total sim time {hist['t'][-1]:.1f} s")

    plot(hist, goals, arrived_flags, tuple(args.obstacle), n_stalled, args.png)


if __name__ == "__main__":
    main()
