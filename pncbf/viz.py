"""Visualize + validate the trained V(x) (PNCBF_SPEC.md §7) — THE DELIVERABLE.

Training curves prove nothing; these do. Three checks, run all before the filter:

  1. Heatmap of V(px, py, theta_fixed) for theta in {0, pi/2, pi, 3pi/2}, with the
     V=0 contour (thick), the true obstacle circle (dashed), and a heading quiver.
     PASS: V=0 contour is asymmetric, bulges AHEAD of the heading, and rotates with
     theta. FAIL: a circle centered on the obstacle, identical across theta.
  2. Assert V(x) >= ell(x) on a dense grid (paper eq. 13a; holds by construction).
  3. Assert V > 0 strictly inside the obstacle (CBF condition 4a).

If plot 1 fails, stop — do not touch the filter.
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
from pncbf.ell import ell, OBS_CENTER, OBS_RADIUS  # noqa: E402

SIZE = 5.0
THETAS = [0.0, np.pi / 2, np.pi, 3 * np.pi / 2]
THETA_LABELS = ["0", "π/2", "π", "3π/2"]


def load_model(path):
    model = VNet()
    model.load_state_dict(torch.load(path, map_location="cpu"))
    model.eval()
    return model


@torch.no_grad()
def eval_V_grid(model, theta, n=300, size=SIZE):
    """V over a dense (px, py) grid at fixed theta. Returns gx, gy, V (n x n)."""
    xs = np.linspace(0, size, n)
    ys = np.linspace(0, size, n)
    gx, gy = np.meshgrid(xs, ys, indexing="xy")
    grid = np.stack([gx.ravel(), gy.ravel(), np.full(gx.size, theta)], axis=-1)
    V = model(torch.tensor(grid, dtype=torch.float32)).numpy().reshape(n, n)
    return gx, gy, V


# --- plot 1: heatmaps -------------------------------------------------------

def plot_heatmaps(model, out_path, n=300):
    import matplotlib.pyplot as plt

    # Diverging encoding centered on the meaningful midpoint V=0:
    # red = positive = UNSAFE, blue = negative = safe, white = the V=0 boundary.
    fields = [eval_V_grid(model, th, n=n) for th in THETAS]
    vmax = max(np.abs(V).max() for _, _, V in fields)

    fig, axes = plt.subplots(2, 2, figsize=(11, 10), constrained_layout=True)
    im = None
    for ax, th, lbl, (gx, gy, V) in zip(axes.ravel(), THETAS, THETA_LABELS, fields):
        im = ax.pcolormesh(gx, gy, V, cmap="RdBu_r", vmin=-vmax, vmax=vmax,
                           shading="auto")
        cs = ax.contour(gx, gy, V, levels=[0.0], colors="k", linewidths=2.5)
        ax.clabel(cs, fmt="V=0", fontsize=8, inline=True)
        # true obstacle circle (dashed)
        ax.add_patch(plt.Circle(OBS_CENTER, OBS_RADIUS, fill=False, ls="--",
                                ec="k", lw=1.5))
        # heading quiver, anchored at the obstacle center
        L = 0.8
        ax.annotate("", xy=(OBS_CENTER[0] + L * np.cos(th), OBS_CENTER[1] + L * np.sin(th)),
                    xytext=tuple(OBS_CENTER),
                    arrowprops=dict(arrowstyle="-|>", color="k", lw=2.2))
        ax.set_aspect("equal")
        ax.set_xlim(0, SIZE)
        ax.set_ylim(0, SIZE)
        ax.set_title(f"θ = {lbl}", fontsize=12, loc="left")
        ax.tick_params(labelsize=8, length=0)

    fig.colorbar(im, ax=axes, shrink=0.85, label="V   (> 0 unsafe,  < 0 safe)")
    fig.suptitle("V(px, py; θ)  with V=0 contour (thick), obstacle (dashed), heading (arrow)",
                 fontsize=13)
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    return out_path


# --- assertion 2: V >= ell --------------------------------------------------

@torch.no_grad()
def check_V_ge_ell(model, n=120, size=SIZE, tol=1e-3):
    """Paper eq. (13a). Dense (px,py,theta) grid. Prints & returns max violation."""
    xs = np.linspace(0, size, n)
    ys = np.linspace(0, size, n)
    thetas = np.linspace(-np.pi, np.pi, 16, endpoint=False)
    gx, gy = np.meshgrid(xs, ys, indexing="xy")
    max_viol = -np.inf
    n_viol = 0
    total = 0
    for th in thetas:
        grid = np.stack([gx.ravel(), gy.ravel(), np.full(gx.size, th)], axis=-1)
        V = model(torch.tensor(grid, dtype=torch.float32)).numpy()
        e = ell(grid)
        viol = e - V  # positive => V < ell => violation
        max_viol = max(max_viol, float(viol.max()))
        n_viol += int((viol > tol).sum())
        total += viol.size
    print(f"[assert 2] V >= ell on {total} grid points: "
          f"max violation (ell - V) = {max_viol:.4e}, "
          f"points over tol={tol}: {n_viol}/{total} ({100 * n_viol / total:.3f}%)")
    ok = max_viol <= tol
    print(f"           {'PASS' if ok else 'FAIL'} (tol {tol})")
    return max_viol, ok


# --- assertion 3: V > 0 inside the obstacle ---------------------------------

@torch.no_grad()
def check_V_pos_interior(model, n_r=40, n_ang=48, n_theta=16,
                         center=OBS_CENTER, radius=OBS_RADIUS, tol=0.0):
    """CBF condition (4a). Sample strictly inside the obstacle disk, all headings.

    Prints & returns min V over the interior.
    """
    center = np.asarray(center, dtype=np.float64)
    rr = np.linspace(0.0, radius, n_r, endpoint=False)  # strictly inside
    aa = np.linspace(0, 2 * np.pi, n_ang, endpoint=False)
    thetas = np.linspace(-np.pi, np.pi, n_theta, endpoint=False)
    pts = []
    for r in rr:
        for a in aa:
            px, py = center[0] + r * np.cos(a), center[1] + r * np.sin(a)
            for th in thetas:
                pts.append([px, py, th])
    pts = np.array(pts)
    V = model(torch.tensor(pts, dtype=torch.float32)).numpy()
    min_v = float(V.min())
    n_bad = int((V <= tol).sum())
    print(f"[assert 3] V > 0 inside obstacle on {V.size} interior samples: "
          f"min V = {min_v:.4e}, points with V<=tol({tol}): {n_bad}/{V.size}")
    ok = min_v > tol
    print(f"           {'PASS' if ok else 'FAIL'}")
    return min_v, ok


def main():
    ap = argparse.ArgumentParser(description="PNCBF visualization + validation (step 4).")
    ap.add_argument("--model", default=os.path.join(_REPO_ROOT, "pncbf", "vnet.pt"))
    ap.add_argument("--out", default=os.path.join(_REPO_ROOT, "pncbf", "v_heatmaps.png"))
    ap.add_argument("--n", type=int, default=300, help="heatmap grid resolution")
    ap.add_argument("--tol-ell", type=float, default=1e-3)
    args = ap.parse_args()

    model = load_model(args.model)

    print("=== plot 1: V heatmaps + V=0 contour ===")
    plot_heatmaps(model, args.out, n=args.n)
    print(f"wrote {args.out}")

    print("\n=== assertions (paper eq. 13a and CBF cond. 4a) ===")
    check_V_ge_ell(model, tol=args.tol_ell)
    check_V_pos_interior(model)


if __name__ == "__main__":
    main()
