#!/usr/bin/env python3
"""Random-walk demo: the G1 continuously walks to a freshly sampled random
point, arrives, then samples a new one -- forever, until the terminal is
killed (Ctrl-C or closing the window).

Reuses G1TurnWalkAutopilot from g1_desktop_controller.py unchanged: same
turn-then-walk state machine, same obstacle-avoidance CBF filter, same
stale-pose watchdog. Patrol mode with a goal_fn just re-samples the goal on
arrival (or after PATROL_STALL_TIMEOUT_S as a backstop if a sampled point
still turns out to be unreachable).

The sampler reject-samples against the obstacle's LIVE tracked position (not
an assumed fixed spot): it keeps drawing points until one sits outside the
same SAFE_DIST_M + GOAL_TOL_M keep-out radius the controller itself uses to
decide a goal is unreachable, plus a small buffer. This is why simulating it
offline (simulate_random_walk_demo.py) showed ~half of naive random points
stalling for a fixed central obstacle -- with reject-sampling that shouldn't
happen anymore, though the obstacle can still drift into a chosen goal after
the fact, which is what PATROL_STALL_TIMEOUT_S remains for.

Bounds are in CRAZYFLIE room-frame x/y coordinates (the same frame the
controller and pose_source already work in) -- NOT robot-relative.

Usage:
    python3 g1_random_walk_demo.py
    python3 g1_random_walk_demo.py --seed 42 --log-csv run.csv
"""
import argparse
import math
import random

import rclpy

from g1_desktop_controller import G1TurnWalkAutopilot, GOAL_TOL_M, SAFE_DIST_M

# Room-frame bounds, in the Crazyflie's x/y coordinates.
X_MIN, X_MAX = -0.8, 1.2
Y_MIN, Y_MAX = -0.8, 1.4

# Extra buffer over the controller's own unreachable-goal radius, so a point
# isn't accepted right on the edge where pose noise could tip it over.
KEEPOUT_BUFFER_M = 0.15
KEEPOUT_RADIUS_M = SAFE_DIST_M + GOAL_TOL_M + KEEPOUT_BUFFER_M
MAX_SAMPLE_ATTEMPTS = 200


class RandomGoalSampler:
    """Callable goal_fn for patrol mode. `node` is set after construction
    (the sampler is needed to produce the very first goal, before the node
    -- and its obstacle_pose link -- exists yet)."""

    def __init__(self, rng):
        self.rng = rng
        self.node = None

    def _obstacle_xy(self):
        if self.node is None:
            return None
        try:
            return self.node.obstacle_pose.get_xy()
        except RuntimeError:
            return None  # no obstacle sample yet -- accept any point

    def __call__(self):
        obstacle = self._obstacle_xy()
        for _ in range(MAX_SAMPLE_ATTEMPTS):
            gx = self.rng.uniform(X_MIN, X_MAX)
            gy = self.rng.uniform(Y_MIN, Y_MAX)
            if obstacle is None:
                return gx, gy
            ox, oy = obstacle
            if math.hypot(gx - ox, gy - oy) >= KEEPOUT_RADIUS_M:
                return gx, gy
        # Obstacle keep-out covers (most of) the room -- fall back to
        # whatever was last drawn; PATROL_STALL_TIMEOUT_S is the backstop.
        return gx, gy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=None,
                     help='RNG seed for reproducible point sequences (default: unseeded)')
    ap.add_argument('--log-csv', default=None,
                     help='optional trajectory CSV log path (see g1_desktop_controller.py)')
    args = ap.parse_args()

    rng = random.Random(args.seed)
    sampler = RandomGoalSampler(rng)
    first_x, first_y = sampler()

    print(f'Random walk over x in [{X_MIN}, {X_MAX}], y in [{Y_MIN}, {Y_MAX}] '
          f'(Crazyflie room frame), keeping {KEEPOUT_RADIUS_M:.2f} m clear of '
          f'the obstacle. Ctrl-C to stop.')

    rclpy.init()
    node = G1TurnWalkAutopilot(
        first_x, first_y, goal_fn=sampler, patrol=True, log_csv=args.log_csv)
    sampler.node = node
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, SystemExit):
        pass
    finally:
        node.pose_source.close()
        node.obstacle_pose.close()
        if node._log_file is not None:
            node._log_file.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
