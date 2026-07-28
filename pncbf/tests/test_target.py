"""Unit test: the discounted (A.8) target reduces to eq. (15) at lam=0 (PNCBF_SPEC.md §6).

'Verify by construction: at lam=0, decay=1 and h_tilde=0, so Z=ell_seg and
 target = max(max_r ell(x_r), V_target(x_T)) — which recovers the undiscounted
 eq. (15) with the typo fixed. Write this as a unit test.'

Runnable directly or via pytest.
"""

import os
import sys

import numpy as np
import torch

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from pncbf.train import discounted_target  # noqa: E402


def test_lam0_reduces_to_eq15(seed=0):
    """At lam=0: target == max(ell_seg.max(dim=1), V_target(x_T))."""
    torch.manual_seed(seed)
    B, K = 256, 100
    ell_seg = torch.randn(B, K + 1)      # arbitrary raw ell values
    V_xT = torch.randn(B)                # arbitrary target-net endpoint values

    target = discounted_target(ell_seg, V_xT, lam=0.0, dt=0.1)
    expected = torch.maximum(ell_seg.max(dim=1).values, V_xT)

    err = float((target - expected).abs().max())
    assert torch.allclose(target, expected, atol=1e-6), \
        f"lam=0 target does not reduce to eq.(15); max abs err={err:.2e}"
    print(f"[lam=0 target] reduces to max(ell_seg.max, V(x_T)); max abs err={err:.2e}")
    return err


def test_target_lower_bounds_ell0(seed=1):
    """Sanity: V >= ell(x_0) by construction (t=0 is in the sup), for any lam.

    The r=0 term of Z is h_tilde[0] + decay[0]*ell_seg[:,0] = ell_seg[:,0], and the
    target is a max over r, so target >= ell_seg[:,0]. (Paper eq. 13a.)
    """
    torch.manual_seed(seed)
    B, K = 128, 100
    ell_seg = torch.randn(B, K + 1)
    V_xT = torch.randn(B)
    for lam in (0.0, 0.05, 0.1):
        target = discounted_target(ell_seg, V_xT, lam=lam, dt=0.1)
        assert torch.all(target >= ell_seg[:, 0] - 1e-6), \
            f"target < ell(x_0) at lam={lam}"
    print("[target >= ell(x_0)] holds for lam in {0, 0.05, 0.1}")


if __name__ == "__main__":
    test_lam0_reduces_to_eq15()
    test_target_lower_bounds_ell0()
    print("ALL TARGET TESTS PASSED")
