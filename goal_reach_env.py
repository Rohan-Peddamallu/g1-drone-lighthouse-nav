
from typing import Optional

import numpy as np
import gymnasium as gym
from gymnasium import spaces


class GoalReachObstacleEnv(gym.Env):
    metadata = {"render_modes": ["human"], "render_fps": 30}

    def __init__(
        self,
        size: float = 5.0,
        dt: float = 0.1,
        max_speed: float = 1.0,
        max_yaw_rate: float = np.pi,
        goal_radius: float = 0.2,
        obstacle_pos=(2.5, 2.5),
        obstacle_radius: float = 0.5,
        max_episode_steps: int = 200,
        reward_mode: str = "displacement",
        progress_coeff: float = 2.0,
        time_penalty: float = 0.01,
        render_mode: Optional[str] = None,
    ):
        super().__init__()
        assert reward_mode in ("displacement", "distance")
        # In displacement mode the per-step progress reward is
        # progress_coeff * (prev_dist - dist), capped at
        # progress_coeff * max_speed * dt when moving straight at full speed.
        # If that cap does not exceed time_penalty, every non-terminal step is
        # <= 0 and there is no positive learning signal, so PPO cannot learn.
        if reward_mode == "displacement":
            assert progress_coeff * max_speed * dt > time_penalty, (
                f"displacement mode is unlearnable: max per-step progress reward "
                f"progress_coeff*max_speed*dt={progress_coeff * max_speed * dt:.4g} "
                f"<= time_penalty={time_penalty:.4g}; every step would be <= 0. "
                f"Increase progress_coeff (or max_speed/dt), or lower time_penalty."
            )
        self.reward_mode = reward_mode
        self.progress_coeff = progress_coeff
        self.time_penalty = time_penalty
        self.size = size
        self.dt = dt
        self.max_speed = max_speed
        self.max_yaw_rate = max_yaw_rate
        self.goal_radius = goal_radius
        self.obstacle_pos = np.array(obstacle_pos, dtype=np.float32)
        self.obstacle_radius = obstacle_radius
        self.max_episode_steps = max_episode_steps
        self.render_mode = render_mode

        # action: (forward_speed, yaw_rate) instead of raw (vx, vy)
        self.action_space = spaces.Box(
            low=np.array([-max_speed, -max_yaw_rate], dtype=np.float32),
            high=np.array([max_speed, max_yaw_rate], dtype=np.float32),
            dtype=np.float32,
        )
        # Body-frame observation. Everything the unicycle controller needs is
        # expressed relative to the agent's current heading, which is far easier
        # to learn from than absolute coordinates:
        #   [agent_x/size, agent_y/size,
        #    dist_to_goal/max_dist, sin(bearing_goal), cos(bearing_goal),
        #    dist_to_obstacle/max_dist, sin(bearing_obstacle), cos(bearing_obstacle)]
        # where bearing_* is the angle to the target measured from the heading.
        self._max_dist = float(np.sqrt(2.0) * size)
        self.observation_space = spaces.Box(
            low=np.array([0.0, 0.0, 0.0, -1.0, -1.0, 0.0, -1.0, -1.0], dtype=np.float32),
            high=np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float32),
            dtype=np.float32,
        )

        self._agent_pos = np.zeros(2, dtype=np.float32)
        self._agent_heading = 0.0
        self._goal_pos = np.zeros(2, dtype=np.float32)
        self._prev_dist_to_goal = 0.0
        self._step_count = 0
        self._fig = None
        self._ax = None

    def _bearing_to(self, target):
        """sin/cos of the angle from the agent's heading to `target`."""
        delta = target - self._agent_pos
        angle_to_target = np.arctan2(delta[1], delta[0])
        bearing = angle_to_target - self._agent_heading
        return np.sin(bearing), np.cos(bearing)

    def _get_obs(self):
        dist_goal = float(np.linalg.norm(self._agent_pos - self._goal_pos))
        dist_obs = float(np.linalg.norm(self._agent_pos - self.obstacle_pos))
        sin_g, cos_g = self._bearing_to(self._goal_pos)
        sin_o, cos_o = self._bearing_to(self.obstacle_pos)
        return np.array(
            [
                self._agent_pos[0] / self.size,
                self._agent_pos[1] / self.size,
                dist_goal / self._max_dist,
                sin_g,
                cos_g,
                dist_obs / self._max_dist,
                sin_o,
                cos_o,
            ],
            dtype=np.float32,
        )

    def _get_info(self):
        return {
            "distance_to_goal": float(np.linalg.norm(self._agent_pos - self._goal_pos)),
            "distance_to_obstacle": float(
                np.linalg.norm(self._agent_pos - self.obstacle_pos)
            ),
        }

    def _sample_free_point(self, margin: float = 0.3, rng=None):
        rng = rng if rng is not None else self.np_random
        while True:
            point = rng.uniform(0, self.size, size=2).astype(np.float32)
            if np.linalg.norm(point - self.obstacle_pos) > self.obstacle_radius + margin:
                return point

    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        self._step_count = 0
        self._agent_pos = self._sample_free_point()
        self._agent_heading = float(self.np_random.uniform(-np.pi, np.pi))
        self._goal_pos = self._sample_free_point()
        self._prev_dist_to_goal = float(np.linalg.norm(self._agent_pos - self._goal_pos))
        return self._get_obs(), self._get_info()

    def step(self, action):
        action = np.clip(
            np.asarray(action, dtype=np.float32),
            self.action_space.low,
            self.action_space.high,
        )
        forward_speed, yaw_rate = float(action[0]), float(action[1])

        self._agent_heading = float(
            np.arctan2(
                np.sin(self._agent_heading + yaw_rate * self.dt),
                np.cos(self._agent_heading + yaw_rate * self.dt),
            )
        )
        heading_dir = np.array(
            [np.cos(self._agent_heading), np.sin(self._agent_heading)], dtype=np.float32
        )
        self._agent_pos = self._agent_pos + forward_speed * heading_dir * self.dt
        self._agent_pos = np.clip(self._agent_pos, 0.0, self.size)
        self._step_count += 1

        dist_to_goal = float(np.linalg.norm(self._agent_pos - self._goal_pos))
        dist_to_obstacle = float(np.linalg.norm(self._agent_pos - self.obstacle_pos))
        collided = dist_to_obstacle < self.obstacle_radius
        reached_goal = dist_to_goal < self.goal_radius
        terminated = bool(reached_goal or collided)
        truncated = self._step_count >= self.max_episode_steps

        if reached_goal:
            reward = 10.0
        elif collided:
            reward = -10.0
        elif self.reward_mode == "displacement":
            reward = (
                self.progress_coeff * (self._prev_dist_to_goal - dist_to_goal)
                - self.time_penalty
            )
        else:
            reward = -0.1 * dist_to_goal - self.time_penalty

        self._prev_dist_to_goal = dist_to_goal

        observation = self._get_obs()
        info = self._get_info()
        info["collided"] = collided
        info["reached_goal"] = reached_goal

        if self.render_mode == "human":
            self.render()

        return observation, reward, terminated, truncated, info

    def render(self):
        if self.render_mode != "human":
            return
        import matplotlib.pyplot as plt

        if self._fig is None:
            self._fig, self._ax = plt.subplots(figsize=(5, 5))
            plt.ion()
            plt.show()

        self._ax.clear()
        self._ax.set_xlim(0, self.size)
        self._ax.set_ylim(0, self.size)
        self._ax.set_aspect("equal")

        obstacle_circle = plt.Circle(self.obstacle_pos, self.obstacle_radius, color="red", alpha=0.4)
        goal_circle = plt.Circle(self._goal_pos, self.goal_radius, color="green", alpha=0.6)
        self._ax.add_patch(obstacle_circle)
        self._ax.add_patch(goal_circle)
        self._ax.plot(*self._agent_pos, "bo", markersize=10)
        arrow_len = 0.4
        self._ax.arrow(
            self._agent_pos[0],
            self._agent_pos[1],
            arrow_len * np.cos(self._agent_heading),
            arrow_len * np.sin(self._agent_heading),
            head_width=0.15,
            head_length=0.15,
            fc="blue",
            ec="blue",
        )

        self._fig.canvas.draw()
        self._fig.canvas.flush_events()
        plt.pause(0.001)

    def close(self):
        if self._fig is not None:
            import matplotlib.pyplot as plt
            plt.close(self._fig)
            self._fig = None


gym.register(
    id="gymnasium_env/GoalReachObstacle-v0",
    entry_point=GoalReachObstacleEnv,
    max_episode_steps=200,
)


if __name__ == "__main__":
    from gymnasium.utils.env_checker import check_env

    env = GoalReachObstacleEnv()
    check_env(env)
    print("Environment passes all Gymnasium checks!")

    obs, info = env.reset(seed=0)
    print("Initial obs:", obs, "info:", info)
    total_reward = 0.0
    for step in range(20):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        print(f"step={step:2d} action={action} obs={obs} reward={reward:.3f} terminated={terminated} truncated={truncated}")
        if terminated or truncated:
            obs, info = env.reset()
    print("Total reward over rollout:", total_reward)
