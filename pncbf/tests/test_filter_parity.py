"""Parity: the OSQP port must match the cvxpy CBF-QP (PNCBF_SPEC.md §8 OSQP port).

cvxpy is the correctness reference; OSQP is the fast loop. They solve the same QP, so
u_safe must agree to solver tolerance over a spread of states (safe, near-boundary,
inside the obstacle) and a spread of nominal controls. Runnable directly or via pytest.
"""

import os
import sys

import numpy as np
import torch

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from pncbf.model import VNet  # noqa: E402
from pncbf.filter import CBFFilter, OSQPFilter  # noqa: E402

TOL = 5e-3  # both solvers run at eps ~1e-6; QP is strongly convex so u is well-determined


def _model():
    m = VNet()
    m.load_state_dict(torch.load(os.path.join(_REPO_ROOT, "pncbf", "vnet.pt"),
                                 map_location="cpu"))
    m.eval()
    return m


def test_osqp_matches_cvxpy(n=400, seed=0, alpha=0.3):
    m = _model()
    lo, hi = np.array([-1.0, -np.pi]), np.array([1.0, np.pi])
    cvx = CBFFilter(m, lo, hi, alpha_gain=alpha)
    osq = OSQPFilter(m, lo, hi, alpha_gain=alpha)

    rng = np.random.default_rng(seed)
    # mix of arena, near-boundary, and interior states + varied headings
    X = np.column_stack([
        rng.uniform(0, 5, n), rng.uniform(0, 5, n), rng.uniform(-np.pi, np.pi, n),
    ])
    # bias a chunk toward the obstacle so near-boundary/interior cases are covered
    X[: n // 3, :2] = np.array([2.5, 2.5]) + rng.uniform(-0.7, 0.7, (n // 3, 2))
    U = rng.uniform(lo, hi, (n, 2))

    max_du = 0.0
    for x, u_nom in zip(X, U):
        u_c, _ = cvx(x, u_nom)
        u_o, _ = osq(x, u_nom)
        max_du = max(max_du, float(np.max(np.abs(u_c - u_o))))
    assert max_du < TOL, f"OSQP vs cvxpy u_safe mismatch: max |du| = {max_du:.2e}"
    print(f"[filter parity] OSQP == cvxpy over {n} states: max |du_safe| = {max_du:.2e}")
    return max_du


if __name__ == "__main__":
    test_osqp_matches_cvxpy()
    print("FILTER PARITY PASSED")
