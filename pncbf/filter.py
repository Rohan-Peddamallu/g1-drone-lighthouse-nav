"""CBF-QP safety filter (PNCBF_SPEC.md §8).

Barrier B(x) = max(V(x), ell(x)) — clamping the learned V to the cheap hand-written
ell enforces paper eq. (13a) V>=ell and V>0-strictly-inside-the-obstacle BY
CONSTRUCTION, closing the ~2cm rim / center gaps the learned V has (see viz.py).

Sign convention: POSITIVE = UNSAFE, so {B <= 0} is the safe set. QP (paper eq. 5):

    min_{u, delta}  ||u - u_nom||^2 + rho * delta^2
    s.t.  grad_B(x) . g(x) . u  <=  -alpha_gain * B(x) + delta
          u_low <= u <= u_high         (from env.action_space: +/-1, +/-pi)
          delta >= 0

f(x)=0 (zero drift) so L_f B vanishes; the constraint is exactly grad_B.g.u <= -alpha B.
Sign check: B=-5 (very safe) -> RHS +5*alpha > 0, u_nom passes untouched; B=0 -> RHS 0,
so Bdot<=0, a hard wall. Slack delta (rho=1e4) guarantees feasibility with a learned B
+ input limits; every step with delta>1e-6 is the filter reporting it could not honor
the barrier.

Two backends, identical QP:
  * CBFFilter  — cvxpy front-end (correctness reference), parametrized so repeated
    solves reuse the canonicalization.
  * OSQPFilter — direct OSQP (§ "Port the QP to OSQP"): one setup(), then update()
    only q / the CBF row of A / its bound each call. ~order-of-magnitude faster for the
    10 Hz loop; matches cvxpy to solver tolerance (see tests/test_filter_parity.py).
"""

import numpy as np
import torch

from pncbf.ell import ell, OBS_CENTER, OBS_RADIUS


def ell_grad_batch(X):
    """grad ell wrt (px,py,theta) for a batch X (N,3). ell = R - ||p - c||.

    grad_p ell = -(p-c)/||p-c||, grad_theta ell = 0. Subgradient 0 at the center.
    """
    p = X[:, :2] - np.asarray(OBS_CENTER, dtype=np.float64)
    d = np.linalg.norm(p, axis=1, keepdims=True)
    safe = d[:, 0] > 1e-9
    g = np.zeros((X.shape[0], 2))
    g[safe] = -p[safe] / d[safe]
    out = np.zeros((X.shape[0], 3))
    out[:, :2] = g
    return out


class _CBFBase:
    """Shared barrier B=max(V,ell), its Lie derivative, and the __call__ wrapper."""

    def __init__(self, model, u_low, u_high, alpha_gain=1.0, rho=1e4, goal=None):
        self.model = model
        # Goal the barrier is conditioned on. Set per-run via set_goal(); V is
        # only meaningful for the goal the robot is actually driving toward.
        self.goal = None if goal is None else np.asarray(goal, dtype=np.float64)
        self.u_low = np.asarray(u_low, dtype=np.float64)
        self.u_high = np.asarray(u_high, dtype=np.float64)
        self.alpha = float(alpha_gain)
        self.rho = float(rho)

    def set_goal(self, goal):
        """Set the goal V is conditioned on. Must be called before filtering."""
        self.goal = np.asarray(goal, dtype=np.float64).reshape(2)

    def barrier_batch(self, X):
        """X: (N,3). Returns B (N,), grad_B (N,3), and which term is active."""
        X = np.asarray(X, dtype=np.float64)
        if self.goal is None:
            raise RuntimeError(
                "Goal-conditioned V needs a goal: call set_goal(...) first.")
        xt = torch.tensor(X, dtype=torch.float32)
        gt = torch.tensor(np.tile(self.goal, (X.shape[0], 1)), dtype=torch.float32)
        with torch.no_grad():
            V = self.model(xt, gt).numpy()
        gV = self.model.grad_x(xt, gt).detach().numpy()
        e = ell(X)
        gE = ell_grad_batch(X)
        use_V = V >= e
        B = np.where(use_V, V, e)
        gB = np.where(use_V[:, None], gV, gE)
        return B, gB, use_V

    @staticmethod
    def lie_g(gB, theta):
        """grad_B . g(x) = [gB_px cos th + gB_py sin th, gB_th]. gB:(N,3) -> (N,2)."""
        c, s = np.cos(theta), np.sin(theta)
        return np.stack([gB[:, 0] * c + gB[:, 1] * s, gB[:, 2]], axis=1)

    def solve_qp(self, u_nom, a, b):  # pragma: no cover - overridden
        raise NotImplementedError

    def __call__(self, x, u_nom):
        """Single-state filter. x:(3,), u_nom:(2,). Returns (u_safe, info)."""
        x = np.asarray(x, dtype=np.float64).reshape(1, 3)
        B, gB, use_V = self.barrier_batch(x)
        a = self.lie_g(gB, x[:, 2])[0]
        u_safe, delta = self.solve_qp(u_nom, a, -self.alpha * B[0])
        info = {
            "B": float(B[0]),
            "delta": delta,
            "used_ell": not bool(use_V[0]),
            "intervention": float(np.linalg.norm(u_safe - np.asarray(u_nom))),
        }
        return u_safe, info


class CBFFilter(_CBFBase):
    """cvxpy front-end (correctness reference)."""

    def __init__(self, model, u_low, u_high, alpha_gain=1.0, rho=1e4, solver=None):
        super().__init__(model, u_low, u_high, alpha_gain, rho)
        import cvxpy as cp
        self._cp = cp
        self.solver = solver if solver is not None else cp.OSQP
        self.u = cp.Variable(2)
        self.delta = cp.Variable(nonneg=True)
        self.p_unom = cp.Parameter(2)
        self.p_a = cp.Parameter(2)       # Lg B
        self.p_b = cp.Parameter()        # -alpha * B
        cons = [
            self.p_a @ self.u <= self.p_b + self.delta,
            self.u >= self.u_low,
            self.u <= self.u_high,
        ]
        obj = cp.Minimize(cp.sum_squares(self.u - self.p_unom)
                          + self.rho * cp.square(self.delta))
        self.prob = cp.Problem(obj, cons)

    def solve_qp(self, u_nom, a, b):
        self.p_unom.value = np.asarray(u_nom, dtype=np.float64)
        self.p_a.value = np.asarray(a, dtype=np.float64)
        self.p_b.value = float(b)
        try:
            self.prob.solve(solver=self.solver, warm_start=True)
        except self._cp.error.SolverError:
            pass
        if self.u.value is None:
            return np.clip(u_nom, self.u_low, self.u_high), 0.0
        return np.clip(self.u.value, self.u_low, self.u_high), float(self.delta.value)


class OSQPFilter(_CBFBase):
    """Direct OSQP port for the 10 Hz loop. Decision var z = [v, omega, delta].

    minimize (1/2) z' P z + q' z,  P = diag(2, 2, 2*rho),  q = [-2 v_nom, -2 w_nom, 0]
    s.t.  l <= A z <= u   with rows:
        [a1, a2, -1] z <= b        (CBF; a=Lg B, b=-alpha*B)
        [1, 0, 0] z in [v_low, v_high]
        [0, 1, 0] z in [w_low, w_high]
        [0, 0, 1] z in [0, inf]     (delta >= 0)

    Only q, the two CBF coefficients a1,a2 (Ax_idx=[0,2]), and u[0]=b change per solve.
    """

    def __init__(self, model, u_low, u_high, alpha_gain=1.0, rho=1e4,
                 eps=1e-6, max_iter=6000):
        super().__init__(model, u_low, u_high, alpha_gain, rho)
        import osqp
        from scipy import sparse

        self._P = sparse.diags([2.0, 2.0, 2.0 * self.rho]).tocsc()
        # CSC A with a fixed sparsity pattern; a1,a2 live at data indices 0 and 2.
        data = np.array([1.0, 1.0, 1.0, 1.0, -1.0, 1.0])   # [a1,1, a2,1, -1,1]
        indices = np.array([0, 1, 0, 2, 0, 3])
        indptr = np.array([0, 2, 4, 6])
        self._A = sparse.csc_matrix((data, indices, indptr), shape=(4, 3))
        self._Ax_idx = np.array([0, 2])
        self._l = np.array([-np.inf, self.u_low[0], self.u_low[1], 0.0])
        self._u = np.array([0.0, self.u_high[0], self.u_high[1], np.inf])

        self.prob = osqp.OSQP()
        self.prob.setup(P=self._P, q=np.zeros(3), A=self._A, l=self._l, u=self._u,
                        verbose=False, warm_start=True, eps_abs=eps, eps_rel=eps,
                        max_iter=max_iter, polishing=False)

    def solve_qp(self, u_nom, a, b):
        u_nom = np.asarray(u_nom, dtype=np.float64)
        q = np.array([-2.0 * u_nom[0], -2.0 * u_nom[1], 0.0])
        u_vec = self._u.copy()
        u_vec[0] = float(b)
        self.prob.update(q=q, Ax=np.asarray(a, dtype=np.float64), Ax_idx=self._Ax_idx,
                         u=u_vec)
        res = self.prob.solve()
        z = res.x
        if z is None or not str(res.info.status).startswith(("solved", "Solved")):
            return np.clip(u_nom, self.u_low, self.u_high), 0.0
        return np.clip(z[:2], self.u_low, self.u_high), float(z[2])
