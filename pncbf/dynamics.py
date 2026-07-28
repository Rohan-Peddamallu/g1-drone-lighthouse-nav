"""Pure-function reimplementation of the env's unicycle step (PNCBF_SPEC.md §2).

State  x = (px, py, theta).   Control  u = (v, omega).
Control-affine with zero drift:  xdot = g(x) u.

Deliberately does NOT call env.step(): the env terminates on collision/goal, but
the max-over-time barrier needs the full horizon regardless (incl. post-collision).
No rewards, no termination, no truncation. Vectorized over a leading batch dim.
"""

import numpy as np

# Action bounds match goal_reach_env.py defaults: max_speed=1.0, max_yaw_rate=pi.
V_BOUNDS = (-1.0, 1.0)
OMEGA_BOUNDS = (-np.pi, np.pi)
SIZE = 5.0  # arena is SIZE x SIZE


def step_dynamics(x, u, dt=0.1, size=SIZE,
                  v_bounds=V_BOUNDS, omega_bounds=OMEGA_BOUNDS):
    """x: (..., 3) = (px, py, theta). u: (..., 2) = (v, omega). Returns next x.

    Matches goal_reach_env.py::step() exactly, in order:
      1. clip u to action bounds,
      2. heading updates FIRST (atan2-wrapped),
      3. position updates using the NEW heading,
      4. clip position to [0, size].
    """
    x = np.asarray(x, dtype=np.float64)
    u = np.asarray(u, dtype=np.float64)

    # 1. clip control
    v = np.clip(u[..., 0], v_bounds[0], v_bounds[1])
    omega = np.clip(u[..., 1], omega_bounds[0], omega_bounds[1])

    px, py, theta = x[..., 0], x[..., 1], x[..., 2]

    # 2. heading first, with atan2 wrapping to (-pi, pi]
    theta_next = np.arctan2(np.sin(theta + omega * dt),
                            np.cos(theta + omega * dt))

    # 3. position using the NEW heading
    px_next = px + v * np.cos(theta_next) * dt
    py_next = py + v * np.sin(theta_next) * dt

    # 4. clip position to the arena
    px_next = np.clip(px_next, 0.0, size)
    py_next = np.clip(py_next, 0.0, size)

    return np.stack([px_next, py_next, theta_next], axis=-1)
