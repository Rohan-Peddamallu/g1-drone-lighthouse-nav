"""Train V(x) with the discounted (A.8) loss (PNCBF_SPEC.md §6).

We implement the DISCOUNTED target (paper eq. A.8), NOT the undiscounted eq. (15):
(15) admits the constant solution V(x)=a, so the paper uses (19)/(A.8) in practice.

Continuous-time (16)/(17):
    h~(x_t, lam) := integral_0^t lam e^{-lam s} ell(x_s) ds
    V_lam(x_0)   := sup_{t>=0} { h~(x_t, lam) + e^{-lam t} ell(x_t) }

Discretized over a K-step segment at dt (left Riemann sum for the integral):
    s      = arange(K+1) * dt
    decay  = exp(-lam * s)
    h_tilde[0]=0, h_tilde[t] = cumsum_{i<t} lam*decay[i]*ell[i]*dt
    Z      = h_tilde + decay * ell_seg
    target = max( Z.max_over_r,  h_tilde[K] + decay[K] * V_target(x_T) )   # detached

At lam=0: decay=1, h_tilde=0, Z=ell_seg, so
    target = max(ell_seg.max, V_target(x_T))   -> recovers eq. (15) with the typo fixed.
(unit-tested in pncbf/tests/test_target.py)

DO NOT judge success by the loss curve: the degenerate V(x)=a gets near-zero loss.
std(V) is the collapse detector; safe_set_volume is the second guard. lam MUST reach
0 by the end of a full run (any lam>0 is not a valid CBF).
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
from pncbf.ell import ell  # noqa: E402


# --- the discounted target (paper A.8) --------------------------------------

def discounted_target(ell_seg, V_xT, lam, dt):
    """Compute the A.8 target for a batch of segments.

    ell_seg: (B, K+1) raw ell along each segment.
    V_xT:    (B,)     target-network value at the segment endpoint x_T.
    lam:     scalar discount rate (>= 0).
    Returns  (B,) target, NOT detached (caller detaches).
    """
    B, Kp1 = ell_seg.shape
    K = Kp1 - 1
    dtype, device = ell_seg.dtype, ell_seg.device

    s = torch.arange(Kp1, device=device, dtype=dtype) * dt          # (K+1,)
    decay = torch.exp(-lam * s)                                     # (K+1,)

    # h~ running integral, left Riemann sum, h~(x_0) = 0
    incr = lam * decay[:-1] * ell_seg[:, :-1] * dt                  # (B, K)
    h_tilde = torch.cat(
        [torch.zeros(B, 1, dtype=dtype, device=device), torch.cumsum(incr, dim=1)],
        dim=1,
    )                                                              # (B, K+1)

    Z = h_tilde + decay * ell_seg                                  # (B, K+1)
    sup_term = Z.max(dim=1).values                                 # sup_{0<=r<=t}{...}
    boot = h_tilde[:, K] + decay[K] * V_xT                         # h~(x_t) + e^{-lam t} V(x_t)
    return torch.maximum(sup_term, boot)


# --- lam schedule -----------------------------------------------------------

def lam_at(step, total_steps, lam0=0.1):
    """Linear anneal from lam0 to 0 over training. Reaches exactly 0 at the end."""
    if total_steps <= 1:
        return 0.0
    frac = step / (total_steps - 1)
    return float(max(0.0, lam0 * (1.0 - frac)))


# --- fixed eval grid for the safe-set-volume metric -------------------------

def make_eval_grid(n=40, size=5.0, thetas=(0.0, np.pi / 2, np.pi, 3 * np.pi / 2),
                   goals=((3.5, 0.6), (1.0, 4.0), (4.5, 4.5))):
    """Dense (px, py, theta) grid crossed with several goals.

    Multiple goals so safe_set_volume measures the volume of the CONDITIONED
    safe set. A single goal would miss collapse in the goal input -- a network
    ignoring the goal entirely would score identically.
    Returns (grid (M,3), goals (M,2)).
    """
    xs = np.linspace(0.0, size, n)
    ys = np.linspace(0.0, size, n)
    pts, gls = [], []
    for gl in goals:
        for th in thetas:
            gx, gy = np.meshgrid(xs, ys, indexing="ij")
            g = np.stack([gx.ravel(), gy.ravel(), np.full(gx.size, th)], axis=-1)
            pts.append(g)
            gls.append(np.tile(np.asarray(gl, dtype=np.float64), (g.shape[0], 1)))
    return (torch.tensor(np.concatenate(pts, axis=0), dtype=torch.float32),
            torch.tensor(np.concatenate(gls, axis=0), dtype=torch.float32))


@torch.no_grad()
def safe_set_volume(model, grid):
    """Fraction of the eval grid with V <= 0 (safe). Collapse guard #2."""
    pts, gls = grid
    return float((model(pts, gls) <= 0).float().mean())


@torch.no_grad()
def goal_sensitivity(model, grid):
    """std of V across GOALS at fixed state. Zero => the goal input is ignored.

    A goal-conditioned V that collapses back to goal-independence would pass
    every check inherited from the unconditioned version; this is the one that
    catches it.
    """
    pts, gls = grid
    v = model(pts, gls)
    n_goal = 3
    per = v.reshape(n_goal, -1)
    return float(per.std(dim=0).mean())


# --- training ---------------------------------------------------------------

def load_dataset(path):
    d = np.load(path)
    x0 = torch.tensor(d["seg_x0"], dtype=torch.float32)
    ell_seg = torch.tensor(d["seg_ell"], dtype=torch.float32)
    xT = torch.tensor(d["seg_xT"], dtype=torch.float32)
    if "seg_goal" not in d:
        raise KeyError(
            f"{path} has no seg_goal: it was built by the pre-goal-conditioned "
            "collect.py. Regenerate it with the current pncbf/collect.py.")
    goal = torch.tensor(d["seg_goal"], dtype=torch.float32)
    return x0, ell_seg, xT, goal


def ema_update(target, online, tau):
    with torch.no_grad():
        for pt, po in zip(target.parameters(), online.parameters()):
            pt.mul_(1.0 - tau).add_(po, alpha=tau)


def train(dataset_path, steps=2000, batch=4096, lr=1e-3, lam0=0.1, tau=0.005,
          dt=0.1, seed=0, log_every=50, strict=False, out=None, log_csv=None):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    x0, ell_seg, xT, goal = load_dataset(dataset_path)
    n = x0.shape[0]
    print(f"dataset: {n} segments, ell_seg {tuple(ell_seg.shape)}")

    model = VNet()
    target_model = VNet()
    target_model.load_state_dict(model.state_dict())
    for p in target_model.parameters():
        p.requires_grad_(False)

    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    grid = make_eval_grid()

    logs = []
    for step in range(steps):
        lam = lam_at(step, steps, lam0)
        idx = rng.integers(0, n, size=batch)
        idx_t = torch.from_numpy(idx)
        xb, ellb, xTb = x0[idx_t], ell_seg[idx_t], xT[idx_t]
        gb = goal[idx_t]

        with torch.no_grad():
            # Same goal for x_0 and x_T: they are points on ONE rollout driven
            # toward that goal, so the bootstrap must be evaluated there too.
            V_xT = target_model(xTb, gb)
            target = discounted_target(ellb, V_xT, lam, dt).detach()

        Vb = model(xb, gb)
        loss = torch.mean((Vb - target) ** 2)

        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        ema_update(target_model, model, tau)

        if step % log_every == 0 or step == steps - 1:
            with torch.no_grad():
                Vd = Vb.detach()
                std_v = float(Vd.std())
                vmin, vmax, vmean = float(Vd.min()), float(Vd.max()), float(Vd.mean())
                ssv = safe_set_volume(model, grid)
                gsens = goal_sensitivity(model, grid)
                loss_v = float(loss.detach())
            rec = dict(step=step, loss=loss_v, lam=lam, std_V=std_v,
                       V_min=vmin, V_max=vmax, V_mean=vmean, safe_set_vol=ssv,
                       goal_sens=gsens)
            logs.append(rec)
            print(f"step {step:5d} | loss {loss_v:8.4f} | lam {lam:.4f} | "
                  f"std(V) {std_v:6.3f} | V[min/mean/max] "
                  f"{vmin:6.2f}/{vmean:6.2f}/{vmax:6.2f} | safe_vol {ssv:.3f} "
                  f"| goal_sens {gsens:.4f}")

    # --- health checks (collapse detectors, NOT the loss curve) -------------
    with torch.no_grad():
        final_std = float(model(x0[:batch], goal[:batch]).std())
        final_ssv = safe_set_volume(model, grid)
        final_gsens = goal_sensitivity(model, grid)
    print("\n=== health checks (PNCBF_SPEC.md §6) ===")
    print(f"final lam           = {lam_at(steps - 1, steps, lam0):.4f}  (must be 0 for a full run)")
    print(f"final std(V)        = {final_std:.3f}  (want > 0.1; -> 0 means collapse)")
    print(f"final safe_set_vol  = {final_ssv:.3f}  (want 0.05..0.95)")
    print(f"final goal_sens     = {final_gsens:.4f}  (want > 0.01; -> 0 means "
          f"the goal input is being IGNORED)")
    healthy = (final_std > 0.1 and 0.05 < final_ssv < 0.95
               and final_gsens > 0.01)
    if strict:
        assert final_std > 0.1, f"COLLAPSE: std(V)={final_std:.3f} <= 0.1"
        assert 0.05 < final_ssv < 0.95, f"safe_set_vol={final_ssv:.3f} out of [0.05,0.95]"
        assert final_gsens > 0.01, (
            f"GOAL COLLAPSE: goal_sens={final_gsens:.4f} <= 0.01 -- V ignores "
            "the goal, which is the whole point of this retrain")
        print("health checks PASSED")
    else:
        print(f"health checks {'PASS' if healthy else 'NOT MET'} "
              f"(not enforced: short run, --strict off)")

    if out:
        torch.save(model.state_dict(), out)
        print(f"saved model -> {out}")
    if log_csv:
        import csv
        with open(log_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(logs[0].keys()))
            w.writeheader()
            w.writerows(logs)
        print(f"saved logs  -> {log_csv}")

    return model, logs


def main():
    ap = argparse.ArgumentParser(description="Train PNCBF V(x) with the A.8 loss.")
    ap.add_argument("--dataset", default=os.path.join(_REPO_ROOT, "pncbf", "dataset.npz"))
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lam0", type=float, default=0.1)
    ap.add_argument("--tau", type=float, default=0.005)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--strict", action="store_true",
                    help="enforce end-of-training health asserts (use for full runs)")
    ap.add_argument("--out", default=None, help="path to save the trained model")
    ap.add_argument("--log-csv", default=None, help="path to save per-log-step metrics")
    args = ap.parse_args()

    train(args.dataset, steps=args.steps, batch=args.batch, lr=args.lr,
          lam0=args.lam0, tau=args.tau, seed=args.seed, log_every=args.log_every,
          strict=args.strict, out=args.out, log_csv=args.log_csv)


if __name__ == "__main__":
    main()
