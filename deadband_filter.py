#!/usr/bin/env python3
"""CBF safety filter for a robot with a gait deadband (non-convex input set).

WHY THIS EXISTS
---------------
pncbf.filter.OSQPFilter solves one QP over a convex box u in [u_low, u_high].
The G1's realizable forward speed is NOT such a box: it is

    v in {0} U [MIN_SPEED, MAX_SPEED]

because below MIN_SPEED the gait generator does not trigger stepping. The
single-QP filter returns speeds in the forbidden gap (0, MIN_SPEED). Rounding
those UP breaches the barrier; rounding DOWN to 0 freezes the robot, and since
the policy then sees an unchanged state it re-issues the same command forever.
Measured: the robot stalls 2.05 m short with the obstacle dead ahead, on 581 of
600 ticks, at every alpha (raising alpha only moves the stall closer in).

The underlying reason is structural: a CBF caps the APPROACH RATE, and a robot
that cannot move slowly cannot obey a speed cap. On such a robot the only
usable lever is DIRECTION.

WHAT THIS DOES
--------------
Enumerate the two convex pieces of the input set and take the better feasible
one -- exact handling of a two-piece non-convex set, not an approximation:

  Branch A (walk):  v in [MIN_SPEED, MAX_SPEED], omega free.  One QP.
  Branch B (turn):  v = 0, omega only.  Closed form, no solver.

Branch B is where the deadlock is actually broken. With v = 0 the barrier
constraint is nearly always satisfied (zero translation cannot reduce
clearance), so naively it would pass omega_nom straight through -- and
omega_nom points at the goal, i.e. at the obstacle. Instead omega is aimed at
the nearest heading where branch A becomes feasible again:

    a_v(theta) = |grad_p B| * cos(theta - phi),   phi = direction of grad_p B

grad_p B points TOWARD the obstacle (B is positive-unsafe). Walking is feasible
iff a_v(theta)*MIN_SPEED + a_omega*omega <= b for some admissible omega, i.e.

    cos(theta - phi) <= (b + |a_omega|*MAX_YAW) / (MIN_SPEED * |grad_p B|)

so the infeasible headings form a cone of half-angle arccos(kappa) about phi.
Branch B rotates out of that cone by the shortest arc. This is the same
direction-space projection the analytic controller uses, applied to the learned
barrier instead of an analytic one.
"""

import math

import numpy as np

# Must sit ABOVE OSQP's solver tolerance (eps_abs/eps_rel = 1e-6). A solve that
# lands on the constraint boundary returns residual slack of order 1e-5, which
# is numerical noise, not infeasibility. Thresholding at 1e-6 classified those
# as infeasible and dumped them into the turn branch -- where the cone test
# then judged the heading already feasible and deferred to the policy's
# omega ~ 0, freezing the robot at v=0, omega=0 permanently.
FEASIBLE_DELTA_TOL = 1e-3

# Rotate to a STRICTLY feasible heading, not the exact cone boundary. Landing
# on the boundary leaves branch A marginal, so the next tick re-enters the turn
# branch and the robot chatters instead of walking.
CONE_MARGIN_RAD = math.radians(8.0)


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def _clamp_with_floor(value, floor, ceiling):
    v = max(-ceiling, min(ceiling, value))
    if 0.0 < v < floor:
        return floor
    if -floor < v < 0.0:
        return -floor
    return v


class DeadbandCBFFilter:
    """Two-branch CBF filter for {0} U [min_speed, max_speed] x [-W, W].

    walk_filter must be an OSQPFilter (or CBFFilter) whose box is
    v in [min_speed, max_speed], omega in [-max_yaw, max_yaw]. Its model and
    alpha_gain define the barrier for both branches.
    """

    def __init__(self, walk_filter, min_speed, max_speed, max_yaw,
                 min_yaw=0.0, kp_yaw=2.0):
        self.walk = walk_filter
        self.min_speed = float(min_speed)
        self.max_speed = float(max_speed)
        self.max_yaw = float(max_yaw)
        self.min_yaw = float(min_yaw)
        self.kp_yaw = float(kp_yaw)
        self.alpha = walk_filter.alpha

    def __call__(self, x, u_nom):
        """x: (3,) = (px, py, theta). u_nom: (2,) = (v, omega).

        Returns (u_safe, info). info['branch'] is 'walk', 'turn' or 'stop'.
        """
        x = np.asarray(x, dtype=np.float64).reshape(3)
        u_nom = np.asarray(u_nom, dtype=np.float64).reshape(2)

        B, gB, use_V = self.walk.barrier_batch(x.reshape(1, 3))
        a = self.walk.lie_g(gB, x[2:3])[0]        # [a_v, a_omega]
        b = -self.alpha * float(B[0])

        # --- Branch A: walk ------------------------------------------------
        u_walk = np.array([
            min(max(u_nom[0], self.min_speed), self.max_speed),
            u_nom[1],
        ])
        u_a, delta_a = self.walk.solve_qp(u_walk, a, b)
        if delta_a <= FEASIBLE_DELTA_TOL:
            return np.asarray(u_a, dtype=np.float64), {
                "B": float(B[0]), "delta": float(delta_a),
                "used_ell": not bool(use_V[0]), "branch": "walk",
                "intervention": float(np.linalg.norm(u_a - u_nom)),
            }

        # --- Branch B: turn in place ---------------------------------------
        omega, branch = self._turn_omega(x, gB[0], a, b, u_nom)
        u_safe = np.array([0.0, omega])
        return u_safe, {
            "B": float(B[0]), "delta": 0.0,
            "used_ell": not bool(use_V[0]), "branch": branch,
            "intervention": float(np.linalg.norm(u_safe - u_nom)),
        }

    def _turn_omega(self, x, gB_row, a, b, u_nom):
        """Pick omega at v=0: rotate toward the nearest walk-feasible heading."""
        grad_p = gB_row[:2]
        a_omega = float(gB_row[2])
        gnorm = float(np.linalg.norm(grad_p))

        if gnorm < 1e-9:
            # No positional gradient: heading cannot change feasibility. Keep
            # the nominal turn, only checking the turn itself is admissible.
            return self._admissible_omega(float(u_nom[1]), a_omega, b), "turn"

        # Widest admissible a_v: walk at the slowest legal speed and spend all
        # available yaw authority on reducing the constraint.
        c = (b + abs(a_omega) * self.max_yaw) / self.min_speed
        kappa = c / gnorm

        if kappa >= 1.0:
            # Every heading is walk-feasible; branch A's infeasibility was not
            # about heading. Nothing to rotate toward.
            return self._admissible_omega(float(u_nom[1]), a_omega, b), "turn"
        if kappa <= -1.0:
            # No heading permits MIN_SPEED -- deep inside. Hold still; zero
            # translation cannot make the barrier worse.
            return 0.0, "stop"

        psi_min = min(math.pi, math.acos(kappa) + CONE_MARGIN_RAD)
        phi = math.atan2(grad_p[1], grad_p[0])     # toward the obstacle
        psi = _wrap(x[2] - phi)

        if abs(psi) >= psi_min:
            # Heading is already clear of the cone, yet branch A was infeasible
            # -- so the block is not the heading (input limits, or a
            # heading-dependent learned term). Deferring to the policy here is
            # what froze the robot: keep rotating away from the obstacle
            # instead, which is always progress.
            omega = _clamp_with_floor(
                math.copysign(self.kp_yaw * CONE_MARGIN_RAD, psi or 1.0),
                self.min_yaw, self.max_yaw)
            return self._admissible_omega(omega, a_omega, b), "turn"

        # Inside the infeasible cone: leave it by the shorter arc. On an exact
        # head-on tie, break toward whichever way the policy already wants.
        if abs(psi) < 1e-6:
            sign = 1.0 if u_nom[1] >= 0.0 else -1.0
        else:
            sign = math.copysign(1.0, psi)
        d_psi = _wrap(sign * psi_min - psi)
        omega = _clamp_with_floor(self.kp_yaw * d_psi, self.min_yaw, self.max_yaw)
        return self._admissible_omega(omega, a_omega, b), "turn"

    def _admissible_omega(self, omega, a_omega, b):
        """Clamp omega so the rotation itself satisfies a_omega*omega <= b.

        Only bites when the barrier is heading-dependent (learned V); for the
        analytic ell term a_omega is exactly 0 and any omega passes.
        """
        omega = float(np.clip(omega, -self.max_yaw, self.max_yaw))
        if abs(a_omega) < 1e-9 or a_omega * omega <= b:
            return omega
        limit = b / a_omega
        omega = min(omega, limit) if a_omega > 0.0 else max(omega, limit)
        return float(np.clip(omega, -self.max_yaw, self.max_yaw))
