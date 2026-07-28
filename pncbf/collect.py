"""Dataset collection for the PNCBF (PNCBF_SPEC.md §4).

Rolls the FROZEN PPO policy pi under the pure step_dynamics (NOT env.step, so the
horizon is never truncated at collision/goal) and stores full trajectories plus
per-step ell values. Segment tuples (x[t], ell_seg, x[t+K]) are emitted for the
discounted loss in step 3 — the raw ell segment is stored, never a precomputed
max, because lam anneals during training and the max would be invalid by the next
epoch.

Pipeline per step:  x -> obs = get_obs(x, GOAL) -> u = pi.predict(obs) -> x' = step_dynamics(x, u).

The goal is FIXED (obs.py::GOAL); V is valid only for that goal (v1 restriction).

Checkpoint: ppo_goal_reach_obstacle. NOTE: this deviates from PNCBF_SPEC.md §1,
which says to use ppo_goal_reach_displacement. That directive assumed displacement
was the 8-dim body-frame policy, but on disk displacement/distance are STALE 6-dim
models trained before commit dc5718d switched the env obs to 8-dim body-frame. Only
ppo_goal_reach_obstacle has an 8-dim observation space matching the current env and
the step-1 get_obs/obs-parity. Since the spec forbids retraining PPO, obstacle is
the only compatible nominal. Verified: 4% collisions, 100% reach the fixed goal
(behaves like the spec's expected ~5%-collision nominal). User confirmed 2026-07-20.
"""

import argparse
import os
import sys

import numpy as np

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from pncbf.dynamics import step_dynamics, SIZE  # noqa: E402
from pncbf.ell import ell  # noqa: E402
from pncbf.obs import get_obs, sample_goals, GOAL, OBS_CENTER  # noqa: E402

DEFAULT_CHECKPOINT = os.path.join(_REPO_ROOT, "ppo_goal_reach_obstacle")
DEFAULT_T = 100  # 10 s at dt=0.1; lets the max-over-time saturate (arena diag ~7 m)
DEFAULT_N = 50_000
OBS_RADIUS = 0.5


def load_policy(checkpoint=DEFAULT_CHECKPOINT):
    """Load the frozen PPO. Always queried with deterministic=True; never updated.

    custom_objects is REQUIRED here, not cosmetic. ppo_goal_reach_obstacle.zip was
    trained on Python 3.14 (macOS); this venv is 3.12. SB3 cloudpickles the
    lr_schedule / clip_range lambdas as raw BYTECODE, which is Python-version
    specific -- deserializing and calling them across versions does not raise, it
    SEGFAULTS the interpreter inside PPO.load(). Overriding them with plain
    constants skips the bad bytecode entirely. Safe because the policy is frozen
    and only ever queried with predict(): neither schedule affects inference, they
    are training-time hyperparameters. The network weights (policy.pth) are a
    normal torch state_dict and load across versions unaffected.
    """
    import zipfile

    import torch
    from stable_baselines3.common.policies import ActorCriticPolicy

    from goal_reach_env import GoalReachObstacleEnv

    path = checkpoint if checkpoint.endswith(".zip") else checkpoint + ".zip"

    # Rebuild the policy from the env's spaces rather than from the pickled
    # ones; policy_kwargs was {} so this is SB3's default MlpPolicy net_arch
    # [64, 64]. load_state_dict(strict=True) is the check that this
    # reconstruction matches what was trained -- a wrong arch raises here
    # instead of silently producing a differently-shaped network.
    env = GoalReachObstacleEnv()
    policy = ActorCriticPolicy(
        observation_space=env.observation_space,
        action_space=env.action_space,
        lr_schedule=lambda _: 0.0,
    )
    with zipfile.ZipFile(path) as zf, zf.open("policy.pth") as fh:
        state_dict = torch.load(fh, map_location="cpu", weights_only=True)
    policy.load_state_dict(state_dict)
    policy.set_training_mode(False)
    return policy


def sample_initial_states(n, rng, size=SIZE):
    """Uniform over the FULL state space: px,py ~ U[0,size], theta ~ U[-pi,pi].

    Deliberately NOT env.reset() — that rejects starts within 0.3 m of the
    obstacle. V must be defined on the unsafe region (that is the whole reason the
    filter exists), so starts inside and adjacent to the obstacle are included.
    """
    px = rng.uniform(0.0, size, size=n)
    py = rng.uniform(0.0, size, size=n)
    theta = rng.uniform(-np.pi, np.pi, size=n)
    return np.stack([px, py, theta], axis=-1)


def rollout(policy, x0, goal=GOAL, T=DEFAULT_T, dt=0.1, size=SIZE):
    """Batched rollout of pi under step_dynamics.

    x0: (N, 3). goal: (2,) shared, or (N, 2) one per rollout -- the latter is
    what the goal-conditioned dataset needs, since V^{h,pi} depends on where
    pi is heading.
    Returns:
      traj:     (N, T+1, 3) physical states,
      ell_traj: (N, T+1)    per-step ell values.
    """
    x0 = np.asarray(x0, dtype=np.float64)
    n = x0.shape[0]
    traj = np.empty((n, T + 1, 3), dtype=np.float64)
    traj[:, 0, :] = x0

    x = x0
    for t in range(T):
        obs = get_obs(x, goal=goal, size=size).astype(np.float32)
        actions, _ = policy.predict(obs, deterministic=True)
        x = step_dynamics(x, np.asarray(actions, dtype=np.float64), dt=dt, size=size)
        traj[:, t + 1, :] = x

    ell_traj = ell(traj)  # (N, T+1), vectorized over batch and time
    return traj, ell_traj


def make_segments(traj, ell_traj, K, goals=None):
    """Emit segment tuples (x[t], ell_seg=ell(x[t:t+K+1]), x[t+K]) (PNCBF_SPEC.md §4).

    For K = T this is one tuple per rollout (the paper's literal Algorithm 1).
    Stores the RAW ell segment (length K+1), not a max — the discounted target
    needs the per-step values and lam anneals during training.

    Returns dict with:
      x0:      (M, 3)      segment start states,
      ell_seg: (M, K+1)    raw ell along each segment,
      xT:      (M, 3)      segment end states (x[t+K]),
      goal:    (M, 2)      the goal that rollout was driven toward.

    Every segment carved from a rollout inherits that rollout's goal -- V is
    conditioned on it, so it must travel with the sample.
    """
    n, Tp1, _ = traj.shape
    T = Tp1 - 1
    if K > T:
        raise ValueError(f"K={K} exceeds rollout horizon T={T}")

    x0_list, seg_list, xT_list, goal_list = [], [], [], []
    for t in range(0, T - K + 1):
        x0_list.append(traj[:, t, :])
        seg_list.append(ell_traj[:, t:t + K + 1])
        xT_list.append(traj[:, t + K, :])
        if goals is not None:
            goal_list.append(goals)

    out = {
        "x0": np.concatenate(x0_list, axis=0),
        "ell_seg": np.concatenate(seg_list, axis=0),
        "xT": np.concatenate(xT_list, axis=0),
    }
    if goals is not None:
        out["goal"] = np.concatenate(goal_list, axis=0)
    return out


def collect_dataset(n=DEFAULT_N, T=DEFAULT_T, K=None, seed=0,
                    checkpoint=DEFAULT_CHECKPOINT, policy=None):
    """Sample starts, roll pi, and emit segment tuples. K defaults to T."""
    if K is None:
        K = T
    rng = np.random.default_rng(seed)
    if policy is None:
        policy = load_policy(checkpoint)

    x0 = sample_initial_states(n, rng)
    goals = sample_goals(n, rng)
    traj, ell_traj = rollout(policy, x0, goal=goals, T=T)
    segments = make_segments(traj, ell_traj, K, goals=goals)

    meta = {
        "n": n, "T": T, "K": K, "seed": seed,
        "goal": np.asarray(GOAL), "goal_conditioned": True,
        "checkpoint": os.path.basename(checkpoint),
    }
    return {"traj": traj, "ell_traj": ell_traj, "segments": segments, "meta": meta}


# --- diagnostics ------------------------------------------------------------

def plot_trajectories(traj, out_path, goal=GOAL, n_show=12, seed=0):
    """Eyeball plot: a handful of trajectories in the arena, obstacle + goal marked.

    Look for: paths curving toward the goal and bending around the obstacle.
    """
    import matplotlib.pyplot as plt

    # Neutral surface + status colors (obstacle = critical red, goal = good green).
    SURFACE, GRID, INK_MUTED = "#fcfcfb", "#e1e0d9", "#898781"
    OBSTACLE, GOAL_C, PATH = "#d03b3b", "#0ca30c", "#2a78d6"

    rng = np.random.default_rng(seed)
    idx = rng.choice(traj.shape[0], size=min(n_show, traj.shape[0]), replace=False)

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.set_facecolor(SURFACE)
    ax.set_xlim(0, SIZE)
    ax.set_ylim(0, SIZE)
    ax.set_aspect("equal")
    ax.grid(color=GRID, linewidth=1, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=INK_MUTED, labelsize=9, length=0)

    ax.add_patch(plt.Circle(OBS_CENTER, OBS_RADIUS, color=OBSTACLE, alpha=0.35,
                            zorder=1, label="obstacle"))
    ax.add_patch(plt.Circle(goal, 0.2, color=GOAL_C, alpha=0.7, zorder=1,
                            label="goal"))

    for i in idx:
        path = traj[i]
        ax.plot(path[:, 0], path[:, 1], color=PATH, linewidth=1.2, alpha=0.8, zorder=2)
        ax.plot(path[0, 0], path[0, 1], "o", color=PATH, markersize=6,
                markeredgecolor=SURFACE, markeredgewidth=1.2, zorder=3)  # start

    goal_str = f"({float(goal[0]):g}, {float(goal[1]):g})"
    ax.set_title(f"{len(idx)} PPO rollouts under step_dynamics (fixed goal {goal_str})",
                 fontsize=11, loc="left", color="#0b0b0b", pad=8)
    handles = [
        plt.Line2D([], [], color=PATH, lw=1.2, label="trajectory"),
        plt.Line2D([], [], marker="o", color=PATH, lw=0, markersize=6, label="start"),
        plt.Line2D([], [], marker="o", color=OBSTACLE, lw=0, markersize=8, label="obstacle"),
        plt.Line2D([], [], marker="o", color=GOAL_C, lw=0, markersize=8, label="goal"),
    ]
    ax.legend(handles=handles, loc="upper left", frameon=False, fontsize=9)

    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    return out_path


def _run_parity():
    """Re-run both step-1 parity tests; abort collection if either fails."""
    from pncbf.tests.test_parity import test_dynamics_parity, test_obs_parity
    test_dynamics_parity()
    test_obs_parity()


def main():
    ap = argparse.ArgumentParser(description="PNCBF dataset collection (step 2).")
    ap.add_argument("--n", type=int, default=DEFAULT_N, help="number of rollouts")
    ap.add_argument("--T", type=int, default=DEFAULT_T, help="rollout horizon (steps)")
    ap.add_argument("--K", type=int, default=None, help="segment length (default T)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    ap.add_argument("--out", default=None, help="npz path to save the dataset")
    ap.add_argument("--plot", default=None, help="path to save a trajectory eyeball plot")
    ap.add_argument("--skip-parity", action="store_true")
    args = ap.parse_args()

    if not args.skip_parity:
        print("=== re-running step-1 parity tests before collection ===")
        _run_parity()

    print(f"=== collecting {args.n} rollouts, T={args.T} ===")
    data = collect_dataset(n=args.n, T=args.T, K=args.K, seed=args.seed,
                           checkpoint=args.checkpoint)
    traj, ell_traj, seg, meta = (
        data["traj"], data["ell_traj"], data["segments"], data["meta"])

    frac_collide = float(np.mean(ell_traj.max(axis=1) > 0))
    print(f"  traj {traj.shape}, ell_traj {ell_traj.shape}")
    print(f"  segments: x0 {seg['x0'].shape}, ell_seg {seg['ell_seg'].shape}, xT {seg['xT'].shape}")
    print(f"  fraction of rollouts that ever collide (max ell > 0): {frac_collide:.3f}")

    if args.plot:
        plot_trajectories(traj, args.plot, goal=meta["goal"])  # ref goal only
        print(f"  wrote trajectory plot -> {args.plot}")

    if args.out:
        np.savez_compressed(
            args.out, traj=traj, ell_traj=ell_traj,
            seg_x0=seg["x0"], seg_ell=seg["ell_seg"], seg_xT=seg["xT"],
            seg_goal=seg["goal"],
            **{f"meta_{k}": v for k, v in meta.items()})
        print(f"  wrote dataset -> {args.out}")


if __name__ == "__main__":
    main()
