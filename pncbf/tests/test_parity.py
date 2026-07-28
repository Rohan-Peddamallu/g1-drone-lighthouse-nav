"""Step-1 parity tests (PNCBF_SPEC.md §4).

Both are cheap and both catch bugs that otherwise only surface after training:

  1. Dynamics parity: step_dynamics(x, u) must match env.step(u) state-for-state.
     A backwards heading/position order is a subtle bug this catches.
  2. Obs parity: get_obs(x, goal) must equal the env's _get_obs() for the same
     internal state. If this fails, the frozen policy is fed the wrong vector.

Runnable directly (`python -m pncbf.tests.test_parity`) or via pytest. No pytest
dependency required.
"""

import os
import sys

import numpy as np

# Make the repo root importable (for goal_reach_env) when run directly.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from goal_reach_env import GoalReachObstacleEnv  # noqa: E402

from pncbf.dynamics import step_dynamics  # noqa: E402
from pncbf.obs import get_obs  # noqa: E402

TOL = 1e-5


def _env_state(env):
    """Read the env's internal physical state as x = (px, py, theta)."""
    return np.array(
        [env._agent_pos[0], env._agent_pos[1], env._agent_heading],
        dtype=np.float64,
    )


def test_dynamics_parity(n_steps=100, seed=0):
    """Apply the same random u to env.step and step_dynamics; states must match.

    Each iteration reads the env's fresh internal state as x and compares a
    single step, so there is no drift accumulation masking a per-step error.
    """
    env = GoalReachObstacleEnv()
    env.reset(seed=seed)
    rng = np.random.default_rng(seed)
    low = env.action_space.low.astype(np.float64)
    high = env.action_space.high.astype(np.float64)

    max_err = 0.0
    for i in range(n_steps):
        x = _env_state(env)
        u = rng.uniform(low, high)

        x_pred = step_dynamics(x, u, dt=env.dt, size=env.size)
        env.step(u)  # advances internal state; ignore reward/term/trunc
        x_env = _env_state(env)

        err = float(np.max(np.abs(x_pred - x_env)))
        max_err = max(max_err, err)
        assert err < TOL, (
            f"dynamics parity failed at step {i}: err={err:.3e}\n"
            f"  x     = {x}\n  u     = {u}\n"
            f"  env   = {x_env}\n  pred  = {x_pred}"
        )

        # If the env terminated (goal/collision), re-seed a fresh state so the
        # comparison keeps running over 100 steps.
        d = float(np.linalg.norm(env._agent_pos - env.obstacle_pos))
        g = float(np.linalg.norm(env._agent_pos - env._goal_pos))
        if d < env.obstacle_radius or g < env.goal_radius:
            env.reset(seed=seed + i + 1)

    print(f"[dynamics parity] {n_steps} steps OK, max abs err = {max_err:.3e}")
    return max_err


def test_obs_parity(n_states=200, seed=1):
    """get_obs(x, goal) must equal env._get_obs() for the same internal state."""
    from pncbf.obs import GOAL

    env = GoalReachObstacleEnv()
    env.reset(seed=seed)
    rng = np.random.default_rng(seed)

    max_err = 0.0
    for i in range(n_states):
        px, py = rng.uniform(0.0, env.size, size=2)
        theta = rng.uniform(-np.pi, np.pi)
        x = np.array([px, py, theta], dtype=np.float64)

        # Set the env's internal state to x and the fixed goal, then read _get_obs.
        env._agent_pos = np.array([px, py], dtype=np.float32)
        env._agent_heading = float(theta)
        env._goal_pos = np.array(GOAL, dtype=np.float32)

        obs_env = env._get_obs().astype(np.float64)
        obs_pred = get_obs(x, goal=GOAL)

        err = float(np.max(np.abs(obs_pred - obs_env)))
        max_err = max(max_err, err)
        assert err < TOL, (
            f"obs parity failed at state {i}: err={err:.3e}\n"
            f"  x    = {x}\n  env  = {obs_env}\n  pred = {obs_pred}"
        )

    print(f"[obs parity] {n_states} states OK, max abs err = {max_err:.3e}")
    return max_err


if __name__ == "__main__":
    test_dynamics_parity()
    test_obs_parity()
    print("ALL PARITY TESTS PASSED")
