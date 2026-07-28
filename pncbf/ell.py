"""Instantaneous constraint ell(x) (PNCBF_SPEC.md §3).

This is the paper's h(x). Sign convention: POSITIVE = UNSAFE (in collision).
Verified against goal_reach_env.py: the env flags a collision iff
    dist_to_obstacle < obstacle_radius,
with obstacle_pos=(2.5, 2.5), obstacle_radius=0.5. So ell(x) > 0 iff dist < 0.5
iff the env collides. A = {ell > 0} is exactly the paper's avoid set (eq. 10).
Vectorized over a leading batch dim.
"""

import numpy as np

# Defaults match goal_reach_env.py. Prefer ell_from_env() to bind these to a
# live env instance so they cannot drift.
OBS_CENTER = np.array([2.5, 2.5])
OBS_RADIUS = 0.5


def ell(x, obs_center=OBS_CENTER, obs_radius=OBS_RADIUS):
    """POSITIVE = in collision. x: (..., 3) or (..., 2). Returns (...,)."""
    x = np.asarray(x, dtype=np.float64)
    obs_center = np.asarray(obs_center, dtype=np.float64)
    return obs_radius - np.linalg.norm(x[..., :2] - obs_center, axis=-1)


def ell_from_env(env):
    """Return an ell() bound to a live env's obstacle params (no drift)."""
    center = np.asarray(env.obstacle_pos, dtype=np.float64)
    radius = float(env.obstacle_radius)

    def _ell(x):
        return ell(x, obs_center=center, obs_radius=radius)

    return _ell
