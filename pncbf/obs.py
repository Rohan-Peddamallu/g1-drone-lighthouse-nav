"""Pure-function reproduction of goal_reach_env.py::_get_obs() (PNCBF_SPEC.md §1).

The policy does NOT see the physical state x=(px,py,theta). It sees an 8-dim
body-frame observation derived from x plus the goal. This reproduces _get_obs()
byte-for-byte (same order, same normalizations) so the frozen PPO can be queried
from the pure dynamics rollout. Any mismatch feeds the policy garbage.

V lives on the 3-dim physical state; this obs exists ONLY to query pi.

For v1 the goal is FIXED (the env randomizes it every episode). V is valid only
for this goal. Conditioning V on the goal is the principled fix, out of scope v1.
"""

import numpy as np

SIZE = 5.0
MAX_DIST = float(np.sqrt(2.0) * SIZE)
OBS_CENTER = np.array([2.5, 2.5])

# Fixed goal for v1 (a free point, as in the uploaded render). V is valid only here.
GOAL = np.array([3.5, 0.6])


def sample_goals(n, rng, size=SIZE, obstacle_pos=OBS_CENTER, obs_radius=0.5,
                 margin=0.3):
    """Uniform free goals, rejecting points on/near the obstacle.

    Mirrors the env's _sample_free_point. Needed once V is conditioned on the
    goal: a goal inside the obstacle is not a state the policy is ever asked
    to reach, so training on it wastes capacity and distorts V.
    """
    out = np.empty((n, 2))
    filled = 0
    while filled < n:
        cand = rng.uniform(0.0, size, size=(n, 2))
        ok = (np.linalg.norm(cand - np.asarray(obstacle_pos), axis=-1)
              > obs_radius + margin)
        take = cand[ok][: n - filled]
        out[filled:filled + len(take)] = take
        filled += len(take)
    return out


def get_obs(x, goal=GOAL, size=SIZE, obstacle_pos=OBS_CENTER):
    """x: (..., 3) = (px, py, theta). Returns (..., 8) body-frame obs.

    goal broadcasts: either (2,) for one shared goal or (..., 2) for a
    per-sample goal (needed by the goal-conditioned dataset).

    Order matches _get_obs():
      [px/size, py/size,
       dist_goal/max_dist, sin(bearing_goal), cos(bearing_goal),
       dist_obs/max_dist,  sin(bearing_obs),  cos(bearing_obs)]
    where bearing = atan2(dy, dx) - heading (relative to the heading).
    """
    x = np.asarray(x, dtype=np.float64)
    goal = np.asarray(goal, dtype=np.float64)
    obstacle_pos = np.asarray(obstacle_pos, dtype=np.float64)
    max_dist = float(np.sqrt(2.0) * size)

    px, py, theta = x[..., 0], x[..., 1], x[..., 2]
    pos = x[..., :2]
    goal_x, goal_y = goal[..., 0], goal[..., 1]

    dist_goal = np.linalg.norm(pos - goal, axis=-1)
    dist_obs = np.linalg.norm(pos - obstacle_pos, axis=-1)

    bearing_g = np.arctan2(goal_y - py, goal_x - px) - theta
    bearing_o = np.arctan2(obstacle_pos[1] - py, obstacle_pos[0] - px) - theta

    return np.stack(
        [
            px / size,
            py / size,
            dist_goal / max_dist,
            np.sin(bearing_g),
            np.cos(bearing_g),
            dist_obs / max_dist,
            np.sin(bearing_o),
            np.cos(bearing_o),
        ],
        axis=-1,
    )
