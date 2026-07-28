"""Filtered-vs-unfiltered evaluation (PNCBF_SPEC.md §9), cvxpy filter.

9a: the trained PPO nominal through the filter (regression check; expected weak, pi is
    already ~95% safe).
9b: THE HEADLINE — an adversarial nominal that drives straight at the obstacle, run
    through the SAME filter unchanged. Theorem 2: the CBF-QP renders {B<=0} forward-
    invariant under ANY nominal, not just the pi that V was trained on.

Rollouts use the pure step_dynamics (parity-verified against env.step) with the env's
termination rules (collide: dist<0.5; reach: dist_goal<0.2; timeout at 200), the fixed
goal (obs.py::GOAL) and env.reset-style free starts. V is goal-conditioned, so
the filter is bound to that same goal via set_goal().
Metrics: collision rate, success rate, mean intervention ||u_safe-u_nom||, and the
fraction of steps with delta>0 (infeasibility). >=500 episodes (pi's ~5% rate needs it).
"""

import argparse
import os
import sys

import numpy as np
import torch

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from pncbf.model import VNet  # noqa: E402
from pncbf.dynamics import step_dynamics  # noqa: E402
from pncbf.ell import ell, OBS_CENTER, OBS_RADIUS  # noqa: E402
from pncbf.obs import get_obs, GOAL  # noqa: E402
from pncbf.filter import CBFFilter, OSQPFilter  # noqa: E402
from pncbf.collect import load_policy  # noqa: E402

SIZE = 5.0
GOAL_RADIUS = 0.2
MAX_STEPS = 200
V_MAX, W_MAX, K_P = 1.0, np.pi, 3.0


def wrap_to_pi(a):
    return np.arctan2(np.sin(a), np.cos(a))


def sample_free_starts(n, rng, margin=0.3):
    """env.reset-style: uniform free points >margin from the obstacle, uniform heading."""
    out = np.empty((n, 3))
    filled = 0
    while filled < n:
        p = rng.uniform(0, SIZE, size=(n, 2))
        ok = np.linalg.norm(p - OBS_CENTER, axis=1) > OBS_RADIUS + margin
        take = p[ok]
        k = min(len(take), n - filled)
        out[filled:filled + k, :2] = take[:k]
        filled += k
    out[:, 2] = rng.uniform(-np.pi, np.pi, size=n)
    return out


# --- nominal policies -------------------------------------------------------

def make_pi_nominal(policy):
    def pi(X):
        obs = get_obs(X, goal=GOAL).astype(np.float32)
        u, _ = policy.predict(obs, deterministic=True)
        return np.asarray(u, dtype=np.float64)
    return pi


def pi_adversarial(X):
    """Drive straight at the obstacle, ignoring the goal (PNCBF_SPEC.md §9b)."""
    bearing = np.arctan2(OBS_CENTER[1] - X[:, 1], OBS_CENTER[0] - X[:, 0])
    err = wrap_to_pi(bearing - X[:, 2])
    v = np.full(X.shape[0], V_MAX)
    w = np.clip(K_P * err, -W_MAX, W_MAX)
    return np.stack([v, w], axis=1)


def pi_zero(X):
    return np.zeros((X.shape[0], 2))


# --- batched rollout --------------------------------------------------------

def run_batch(nominal, filt=None, n=500, seed=0, n_traj=12, dt=0.1):
    """Roll n episodes. Returns metrics dict + a few trajectories for plotting."""
    rng = np.random.default_rng(seed)
    X = sample_free_starts(n, rng)

    active = np.ones(n, dtype=bool)
    collided = np.zeros(n, dtype=bool)
    reached = np.zeros(n, dtype=bool)

    traj = [X[:n_traj, :2].copy()]  # store positions of the first n_traj episodes
    sum_interv = 0.0
    n_active_steps = 0
    n_delta_pos = 0

    for t in range(MAX_STEPS):
        if not active.any():
            break
        idx = np.where(active)[0]
        Xa = X[idx]
        Ua = nominal(Xa)

        if filt is not None:
            B, gB, _ = filt.barrier_batch(Xa)
            A = filt.lie_g(gB, Xa[:, 2])
            bvec = -filt.alpha * B
            Us = np.empty_like(Ua)
            for j in range(len(idx)):
                u, d = filt.solve_qp(Ua[j], A[j], bvec[j])
                Us[j] = u
                if d > 1e-6:
                    n_delta_pos += 1
            sum_interv += float(np.linalg.norm(Us - Ua, axis=1).sum())
            n_active_steps += len(idx)
            Ua = Us

        Xa_next = step_dynamics(Xa, Ua, dt=dt, size=SIZE)
        X[idx] = Xa_next

        d_obs = np.linalg.norm(Xa_next[:, :2] - OBS_CENTER, axis=1)
        d_goal = np.linalg.norm(Xa_next[:, :2] - GOAL, axis=1)
        hit = d_obs < OBS_RADIUS
        got = d_goal < GOAL_RADIUS
        collided[idx[hit]] = True
        reached[idx[got & ~hit]] = True  # collision takes priority
        done = hit | got
        active[idx[done]] = False

        traj.append(X[:n_traj, :2].copy())

    metrics = {
        "n": n,
        "collision_rate": float(collided.mean()),
        "success_rate": float(reached.mean()),
        "timeout_rate": float((~collided & ~reached).mean()),
        "mean_intervention": (sum_interv / n_active_steps) if n_active_steps else 0.0,
        "delta_pos_frac": (n_delta_pos / n_active_steps) if n_active_steps else 0.0,
    }
    return metrics, np.stack(traj, axis=1)  # traj: (n_traj, T+1, 2)


def fmt(m):
    return (f"collision {100*m['collision_rate']:5.1f}%  "
            f"success {100*m['success_rate']:5.1f}%  "
            f"timeout {100*m['timeout_rate']:5.1f}%  "
            f"mean|u_safe-u_nom| {m['mean_intervention']:.3f}  "
            f"delta>0 {100*m['delta_pos_frac']:.2f}%")


# --- plots ------------------------------------------------------------------

def _arena(ax, title):
    import matplotlib.pyplot as plt
    ax.add_patch(plt.Circle(OBS_CENTER, OBS_RADIUS, color="#d03b3b", alpha=0.35, zorder=1))
    ax.add_patch(plt.Circle(GOAL, GOAL_RADIUS, color="#0ca30c", alpha=0.7, zorder=1))
    ax.set_xlim(0, SIZE); ax.set_ylim(0, SIZE); ax.set_aspect("equal")
    ax.set_title(title, fontsize=11, loc="left")
    ax.tick_params(labelsize=8, length=0)


def plot_overlay(traj_unf, traj_filt, out, title_l, title_r):
    import matplotlib.pyplot as plt
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 5.4))
    _arena(a1, title_l)
    for p in traj_unf:
        a1.plot(p[:, 0], p[:, 1], color="#d03b3b", lw=1.1, alpha=0.8, zorder=2)
        a1.plot(p[0, 0], p[0, 1], "o", color="#d03b3b", ms=4, zorder=3)
    _arena(a2, title_r)
    for p in traj_filt:
        a2.plot(p[:, 0], p[:, 1], color="#2a78d6", lw=1.1, alpha=0.8, zorder=2)
        a2.plot(p[0, 0], p[0, 1], "o", color="#2a78d6", ms=4, zorder=3)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="PNCBF eval 9a + 9b (cvxpy filter).")
    ap.add_argument("--model", default=os.path.join(_REPO_ROOT, "pncbf", "vnet.pt"))
    ap.add_argument("--episodes", type=int, default=500)
    ap.add_argument("--alpha", type=float, default=0.3,
                    help="class-K gain; 0.3 is the characterized operating point")
    ap.add_argument("--backend", choices=["osqp", "cvxpy"], default="osqp",
                    help="osqp = fast loop solver (default); cvxpy = correctness reference")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    model = VNet()
    model.load_state_dict(torch.load(args.model, map_location="cpu"))
    model.eval()
    policy = load_policy()
    env_low = np.array([-1.0, -np.pi]); env_high = np.array([1.0, np.pi])
    Filter = OSQPFilter if args.backend == "osqp" else CBFFilter
    filt = Filter(model, env_low, env_high, alpha_gain=args.alpha)
    # V is goal-conditioned now; this eval drives to the single fixed GOAL, so
    # bind the barrier to it once.
    filt.set_goal(GOAL)
    print(f"filter backend: {args.backend}")
    pi_nom = make_pi_nominal(policy)
    N = args.episodes

    print(f"=== 9a: trained PPO nominal (n={N}, alpha={args.alpha}) ===")
    m_unf, tu = run_batch(pi_nom, filt=None, n=N, seed=args.seed)
    m_flt, tf = run_batch(pi_nom, filt=filt, n=N, seed=args.seed)
    print(f"  unfiltered : {fmt(m_unf)}")
    print(f"  filtered   : {fmt(m_flt)}")
    plot_overlay(tu, tf, os.path.join(_REPO_ROOT, "pncbf", "eval_9a_ppo.png"),
                 "9a unfiltered PPO", "9a filtered PPO")

    print(f"\n=== 9b: ADVERSARIAL nominal (straight at obstacle) (n={N}) ===")
    a_unf, au = run_batch(pi_adversarial, filt=None, n=N, seed=args.seed)
    a_flt, af = run_batch(pi_adversarial, filt=filt, n=N, seed=args.seed)
    print(f"  unfiltered : {fmt(a_unf)}")
    print(f"  filtered   : {fmt(a_flt)}")
    plot_overlay(au, af, os.path.join(_REPO_ROOT, "pncbf", "eval_9b_adversarial.png"),
                 "9b adversarial (unfiltered)", "9b adversarial (filtered)")

    print(f"\n=== zero control (n={N}) ===")
    z_unf, _ = run_batch(pi_zero, filt=None, n=N, seed=args.seed)
    z_flt, _ = run_batch(pi_zero, filt=filt, n=N, seed=args.seed)
    print(f"  unfiltered : {fmt(z_unf)}")
    print(f"  filtered   : {fmt(z_flt)}")

    print("\n=== summary (collision rate) ===")
    print(f"  {'nominal':<14}{'unfiltered':>12}{'filtered':>12}")
    for name, u, f in [("trained PPO", m_unf, m_flt), ("adversarial", a_unf, a_flt),
                       ("zero control", z_unf, z_flt)]:
        print(f"  {name:<14}{100*u['collision_rate']:>11.1f}%{100*f['collision_rate']:>11.1f}%")


if __name__ == "__main__":
    main()
