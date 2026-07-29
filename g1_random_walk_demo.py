#!/usr/bin/env python3
"""Random-walk demo: the G1 continuously walks to a freshly sampled random
point, arrives, then samples a new one -- forever, until the terminal is
killed (Ctrl-C or closing the window).

Reuses G1TurnWalkAutopilot from g1_desktop_controller.py unchanged: same
turn-then-walk state machine, same obstacle-avoidance CBF filter, same
stale-pose watchdog. Patrol mode with a goal_fn just re-samples the goal on
arrival (or after PATROL_STALL_TIMEOUT_S as a backstop if a sampled point
still turns out to be unreachable).

goal_fn is called as goal_fn(node), including for the very first goal (which
G1TurnWalkAutopilot resolves internally, after obstacle_pose is connected) --
so the sampler always has a live obstacle fix to reject-sample against, never
just the caller's best guess before the node exists.

The sampler reject-samples against the obstacle's LIVE tracked position: it
keeps drawing points until one sits outside the same SAFE_DIST_M + GOAL_TOL_M
keep-out radius the controller itself uses to decide a goal is unreachable,
plus a small buffer. Simulated offline in simulate_random_walk_demo.py.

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


def make_goal_fn(rng):
    def goal_fn(node):
        obstacle = None
        try:
            obstacle = node.obstacle_pose.get_xy()
        except RuntimeError:
            pass  # no obstacle sample yet -- accept any point this call

        for _ in range(MAX_SAMPLE_ATTEMPTS):
            gx = rng.uniform(X_MIN, X_MAX)
            gy = rng.uniform(Y_MIN, Y_MAX)
            if obstacle is None:
                return gx, gy
            ox, oy = obstacle
            if math.hypot(gx - ox, gy - oy) >= KEEPOUT_RADIUS_M:
                return gx, gy
        # Obstacle keep-out covers (most of) the room -- fall back to
        # whatever was last drawn; PATROL_STALL_TIMEOUT_S is the backstop.
        return gx, gy
    return goal_fn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=None,
                     help='RNG seed for reproducible point sequences (default: unseeded)')
    ap.add_argument('--log-csv', default=None,
                     help='optional trajectory CSV log path (see g1_desktop_controller.py)')
    args = ap.parse_args()

    rng = random.Random(args.seed)
    goal_fn = make_goal_fn(rng)

    print(f'Random walk over x in [{X_MIN}, {X_MAX}], y in [{Y_MIN}, {Y_MAX}] '
          f'(Crazyflie room frame), keeping {KEEPOUT_RADIUS_M:.2f} m clear of '
          f'the obstacle. Ctrl-C to stop.')

    rclpy.init()
    # goal_x/goal_y here are placeholders -- overwritten inside __init__ once
    # obstacle_pose is connected and goal_fn(node) can be called for real.
    node = G1TurnWalkAutopilot(
        0.0, 0.0, goal_fn=goal_fn, patrol=True, log_csv=args.log_csv)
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
