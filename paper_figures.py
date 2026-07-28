#!/usr/bin/env python3
"""Additional paper figures built on top of simulate_obstacle_avoidance.py and
simulate_pncbf_controller.py -- no new control logic, just new views of the
same simulators.

Usage:
    python3 paper_figures.py margin      [--png safety_margin.png]
    python3 paper_figures.py alpha       [--png alpha_sweep.png]
    python3 paper_figures.py montecarlo  [--png montecarlo.png] [-n 300]
    python3 paper_figures.py compare     [--png learned_vs_analytic.png]
    python3 paper_figures.py all
"""
import argparse
import math
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle
from matplotlib.lines import Line2D

import simulate_obstacle_avoidance as soa

COLOR_H = "#0C7566"
COLOR_D = "#4B4FC4"
COLOR_BAD = "#C43030"
COLOR_ANALYTIC = "#0C7566"
COLOR_LEARNED = "#4B4FC4"
COLOR_OBSTACLE = "#B0590A"
COLOR_GOAL = "#AC2C68"


# ---------------------------------------------------------------- figure 1 -
def fig_margin(png):
    """h(t) and center-distance vs the collision/safety boundary, for the
    dead-center scenario, over the analytic CircleBarrier run."""
    name, start, yaw, goal, obs, ovel, limit_s = soa.SCENARIOS[0]
    sim = soa.ObstacleSim(start, yaw, goal, obs, ovel)
    sim.run(limit_s=limit_s)

    t = sim.hist["t"]
    d = sim.hist["dist_obs"]
    h = [di - soa.SAFE_DIST_M for di in d]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.2))

    ax1.plot(t, d, color=COLOR_D, lw=1.8, label="center distance to obstacle")
    ax1.axhline(soa.COLLISION_DIST_M, color=COLOR_BAD, ls="--", lw=1.2,
                label=f"collision ({soa.COLLISION_DIST_M:.2f} m)")
    ax1.axhline(soa.SAFE_DIST_M, color="0.4", ls=":", lw=1.2,
                label=f"safety boundary ({soa.SAFE_DIST_M:.2f} m)")
    ax1.set_xlabel("t (s)")
    ax1.set_ylabel("distance (m)")
    ax1.set_title("Clearance over time")
    ax1.legend(fontsize=7, loc="upper left")
    ax1.grid(alpha=0.3)

    ax2.plot(t, h, color=COLOR_H, lw=1.8)
    ax2.axhline(0.0, color=COLOR_BAD, ls="--", lw=1.2, label="h = 0 (boundary)")
    ax2.fill_between(t, h, 0, where=[hi < 0 for hi in h], color=COLOR_BAD,
                     alpha=0.15)
    ax2.set_xlabel("t (s)")
    ax2.set_ylabel("h(x) = d - SAFE_DIST_M  (m)")
    ax2.set_title("Barrier value h(t)")
    ax2.legend(fontsize=8, loc="upper left")
    ax2.grid(alpha=0.3)

    fig.suptitle(f'Safety margin -- "{name}"', fontsize=11)
    fig.tight_layout()
    fig.savefig(png, dpi=180)
    print(f"Wrote {png}  (min h = {min(h):.3f} m, "
          f"min clearance = {min(d):.3f} m)")


# ---------------------------------------------------------------- figure 2 -
def fig_alpha_sweep(png, alphas=(0.75, 1.5, 3.0)):
    """Re-run the dead-center scenario at several CBF_ALPHA values."""
    name, start, yaw, goal, obs, ovel, limit_s = soa.SCENARIOS[0]
    original_alpha = soa.CBF_ALPHA

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.6))
    colors = plt.cm.viridis(np.linspace(0.15, 0.85, len(alphas)))

    ax1.add_patch(Circle(obs, soa.OBSTACLE_RADIUS_M, color=COLOR_OBSTACLE, alpha=0.6))
    ax1.add_patch(Circle(obs, soa.SAFE_DIST_M, color=COLOR_OBSTACLE, alpha=0.10))
    ax1.plot(*goal, "*", color=COLOR_GOAL, markersize=16, zorder=5)

    try:
        for alpha, color in zip(alphas, colors):
            soa.CBF_ALPHA = alpha
            sim = soa.ObstacleSim(start, yaw, goal, obs, ovel)
            sim.run(limit_s=limit_s)
            clearance = min(sim.hist["dist_obs"]) - soa.COLLISION_DIST_M
            label = (f"alpha={alpha:g}  "
                     f"({'reached' if sim.arrived else 'stalled'}, "
                     f"{sim.t:.1f}s, clearance {clearance:+.2f} m)")
            ax1.plot(sim.hist["x"], sim.hist["y"], color=color, lw=2.0, label=label)
            ax2.plot(sim.hist["t"], sim.hist["dist_obs"], color=color, lw=1.8,
                     label=f"alpha={alpha:g}")
    finally:
        soa.CBF_ALPHA = original_alpha

    ax1.set_xlabel("X (m)")
    ax1.set_ylabel("Y (m)")
    ax1.set_aspect("equal", adjustable="datalim")
    ax1.set_title("Trajectory vs. CBF_ALPHA")
    ax1.legend(fontsize=7, loc="lower right")
    ax1.grid(alpha=0.3)

    ax2.axhline(soa.COLLISION_DIST_M, color=COLOR_BAD, ls="--", lw=1.0,
                label="collision")
    ax2.axhline(soa.SAFE_DIST_M, color="0.4", ls=":", lw=1.0, label="boundary")
    ax2.set_xlabel("t (s)")
    ax2.set_ylabel("distance to obstacle (m)")
    ax2.set_title("Clearance vs. time")
    ax2.legend(fontsize=7, loc="upper left")
    ax2.grid(alpha=0.3)

    fig.suptitle(f'CBF_ALPHA sensitivity -- "{name}"', fontsize=11)
    fig.tight_layout()
    fig.savefig(png, dpi=180)
    print(f"Wrote {png}")


# ---------------------------------------------------------------- figure 3 -
def fig_montecarlo(png, n=300, seed=0):
    """Randomize obstacle/goal placement, run the analytic filter n times,
    histogram min clearance and report the success rate."""
    rng = random.Random(seed)
    start = (0.0, 0.0)
    yaw = 90.0
    limit_s = 45.0

    clearances, arrived_flags, collided_flags = [], [], []
    for _ in range(n):
        goal = (rng.uniform(-1.5, 1.5), rng.uniform(2.0, 3.5))
        # keep obstacle roughly between start and goal, with noise
        obs = (rng.uniform(-1.0, 1.0), rng.uniform(1.0, 2.5))
        sim = soa.ObstacleSim(start, yaw, goal, obs)
        sim.run(limit_s=limit_s)
        clearances.append(sim.min_obstacle_dist - soa.COLLISION_DIST_M)
        arrived_flags.append(sim.arrived)
        collided_flags.append(sim.min_obstacle_dist < soa.COLLISION_DIST_M)

    n_collide = sum(collided_flags)
    n_arrive = sum(arrived_flags)

    fig, ax = plt.subplots(figsize=(7, 4.6))
    colors = [COLOR_BAD if c else COLOR_H for c in collided_flags]
    ax.hist([c for c, bad in zip(clearances, collided_flags) if not bad],
            bins=30, color=COLOR_H, alpha=0.8, label="collision-free trials")
    if n_collide:
        ax.hist([c for c, bad in zip(clearances, collided_flags) if bad],
                bins=30, color=COLOR_BAD, alpha=0.8, label="collisions")
    ax.axvline(0.0, color="0.2", ls="--", lw=1.2, label="contact (clearance=0)")
    ax.set_xlabel("min clearance over run  (m, negative = penetration)")
    ax.set_ylabel("count")
    ax.set_title(f"Monte Carlo robustness, n={n} random obstacle/goal placements\n"
                 f"{n_arrive}/{n} reached goal, {n_collide}/{n} collided")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(png, dpi=180)
    print(f"Wrote {png}  ({n_arrive}/{n} reached goal, {n_collide}/{n} collided, "
          f"mean clearance {sum(clearances)/n:+.3f} m)")


# ---------------------------------------------------------------- figure 4 -
def fig_compare(png, t_limit=60.0):
    """Analytic CircleBarrier vs the learned PNCBF filter, on the shared
    scenario set defined in simulate_pncbf_controller.py."""
    import torch
    import simulate_pncbf_controller as spc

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

    scenarios = spc.SCENARIOS
    fig, axes = plt.subplots(1, len(scenarios), figsize=(4.6 * len(scenarios), 4.8))
    axes = np.atleast_1d(axes)

    for ax, sc in zip(axes, scenarios):
        obstacle_vel = sc.get("obstacle_vel", (0.0, 0.0))

        learned = spc.PNCBFSim(policy, filt, sc["start"], sc["start_yaw_deg"],
                               sc["goal"], sc["obstacle"], obstacle_vel,
                               use_filter=True).run(t_limit)
        analytic = soa.ObstacleSim(sc["start"], sc["start_yaw_deg"], sc["goal"],
                                   sc["obstacle"], obstacle_vel)
        analytic.run(limit_s=t_limit)

        ox, oy = learned.hist["ox"][-1], learned.hist["oy"][-1]
        ax.add_patch(Circle((ox, oy), soa.OBSTACLE_RADIUS_M, color=COLOR_OBSTACLE, alpha=0.6))
        ax.add_patch(Circle((ox, oy), soa.SAFE_DIST_M, color=COLOR_OBSTACLE, alpha=0.10))
        if obstacle_vel != (0.0, 0.0):
            ax.plot(learned.hist["ox"], learned.hist["oy"], "--",
                    color=COLOR_OBSTACLE, lw=1.0, alpha=0.7)

        ax.plot(analytic.hist["x"], analytic.hist["y"], color=COLOR_ANALYTIC,
                lw=2.2, label="analytic CBF (CircleBarrier)")
        ax.plot(learned.hist["x"], learned.hist["y"], color=COLOR_LEARNED,
                lw=2.2, ls="--", label="learned PNCBF filter")

        ax.plot(*sc["goal"], "*", color=COLOR_GOAL, markersize=15, zorder=5)
        ax.plot(*sc["start"], "o", color="#333", markersize=6, zorder=5)

        a_clear = analytic.min_obstacle_dist - soa.COLLISION_DIST_M
        l_clear = learned.min_obstacle_dist - soa.COLLISION_DIST_M
        ax.set_title(f"{sc['name']}\nanalytic: {'reached' if analytic.arrived else 'stall'} "
                     f"({a_clear:+.2f} m)  |  learned: "
                     f"{'reached' if learned.arrived else 'stall'} ({l_clear:+.2f} m)",
                     fontsize=8)
        ax.set_xlabel("X (m)")
        ax.set_ylabel("Y (m)")
        ax.set_aspect("equal", adjustable="datalim")
        ax.grid(alpha=0.3)

    handles = [
        Line2D([], [], color=COLOR_ANALYTIC, lw=2.2, label="analytic CBF (CircleBarrier)"),
        Line2D([], [], color=COLOR_LEARNED, lw=2.2, ls="--", label="learned PNCBF filter"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False,
              fontsize=9, bbox_to_anchor=(0.5, -0.03))
    fig.suptitle("Learned (PNCBF) vs. analytic (CircleBarrier) safety filter", fontsize=12)
    fig.tight_layout(rect=[0, 0.04, 1, 0.96])
    fig.savefig(png, dpi=180, bbox_inches="tight")
    print(f"Wrote {png}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("which", choices=["margin", "alpha", "montecarlo", "compare", "all"])
    ap.add_argument("--png", default=None)
    ap.add_argument("-n", type=int, default=300, help="Monte Carlo trial count")
    args = ap.parse_args()

    jobs = {
        "margin": lambda: fig_margin(args.png or "safety_margin.png"),
        "alpha": lambda: fig_alpha_sweep(args.png or "alpha_sweep.png"),
        "montecarlo": lambda: fig_montecarlo(args.png or "montecarlo.png", n=args.n),
        "compare": lambda: fig_compare(args.png or "learned_vs_analytic.png"),
    }

    if args.which == "all":
        for fn in jobs.values():
            fn()
    else:
        jobs[args.which]()


if __name__ == "__main__":
    main()
