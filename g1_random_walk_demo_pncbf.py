#!/usr/bin/env python3
"""Random-walk demo, PNCBF version: the G1 continuously walks to a freshly
sampled random point using the learned RL+PNCBF autopilot (g1_pncbf_controller.py)
instead of the analytic CBF one -- arrives, samples a new point, forever,
until the terminal is killed (Ctrl-C or closing the window).

Same idea as g1_random_walk_demo.py, just pointed at G1PNCBFAutopilot: same
turn-free RL policy + learned barrier filter, same stale-pose watchdogs, same
patrol/goal_fn mechanism (goal_fn is called as goal_fn(node), including for
the very first goal, which is resolved after obstacle_pose connects).

The sampler reject-samples against the obstacle's LIVE tracked position,
keeping clear of pncbf.ell.OBS_RADIUS (the physical obstacle size the learned
barrier enforces) plus GOAL_TOL_M plus a buffer -- analogous to the analytic
version's SAFE_DIST_M + GOAL_TOL_M keep-out, though this controller has no
explicit "unreachable goal" detection, so PATROL_STALL_TIMEOUT_S is the only
backstop if a sampled point turns out to be bad anyway.

Bounds are in CRAZYFLIE room-frame x/y coordinates -- NOT robot-relative --
and should be well inside the 5x5 m arena box the PNCBF network was trained
over (see ArenaTransform.in_distribution in g1_pncbf_controller.py); the
controller holds and errors if the robot's arena-mapped position ever leaves
that box.  
"add noise to the obstacle and see how the robot reacts to it with and without the rl and cbf policy to show the affect the pncbf has
" future work includes showing how robot does in unbounded or unsure states as we only have that data in simulation not fully applicable on hardware
" equations in paper should be related to rl and cbf

Usage:
    python3 g1_random_walk_demo_pncbf.py
    python3 g1_random_walk_demo_pncbf.py --seed 42
"""
import argparse
import math
import random

import rclpy

from g1_pncbf_controller import G1PNCBFAutopilot, GOAL_TOL_M
from pncbf.ell import OBS_RADIUS

# Room-frame bounds, in the Crazyflie's x/y coordinates.
X_MIN, X_MAX = -0.8, 1.2
Y_MIN, Y_MAX = -0.8, 1.4

# Extra buffer over the network's enforced obstacle radius, so a point isn't
# accepted right on the edge where pose noise could tip it over.
KEEPOUT_BUFFER_M = 0.15
KEEPOUT_RADIUS_M = OBS_RADIUS + GOAL_TOL_M + KEEPOUT_BUFFER_M
MAX_SAMPLE_ATTEMPTS = 200

# Hard physical safety perimeter, in ROOM-frame metres, passed to
# G1PNCBFAutopilot(room_bounds=...): a margin beyond the sampled box. This is
# NOT the same as the network's trained arena box -- simulated offline
# (simulate_random_walk_demo_pncbf.py), the PPO+PNCBF combination was
# observed to drift 2-3 m off course on a difficult goal before that check
# caught it. This one holds the robot much sooner.
ROOM_BOUND_MARGIN_M = 0.5
ROOM_BOUNDS = (X_MIN - ROOM_BOUND_MARGIN_M, X_MAX + ROOM_BOUND_MARGIN_M,
              Y_MIN - ROOM_BOUND_MARGIN_M, Y_MAX + ROOM_BOUND_MARGIN_M)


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
        return gx, gy
    return goal_fn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=None,
                     help='RNG seed for reproducible point sequences (default: unseeded)')
    args = ap.parse_args()

    rng = random.Random(args.seed)
    goal_fn = make_goal_fn(rng)

    print(f'PNCBF random walk over x in [{X_MIN}, {X_MAX}], y in [{Y_MIN}, {Y_MAX}] '
          f'(Crazyflie room frame), keeping {KEEPOUT_RADIUS_M:.2f} m clear of '
          f'the obstacle, hard safety bound {ROOM_BOUNDS}. Ctrl-C to stop.')

    rclpy.init()
    # goal_x/goal_y here are placeholders -- overwritten inside __init__ once
    # obstacle_pose is connected and goal_fn(node) can be called for real.
    node = G1PNCBFAutopilot(0.0, 0.0, goal_fn=goal_fn, patrol=True,
                            room_bounds=ROOM_BOUNDS)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, SystemExit):
        pass
    finally:
        node.pose_source.close()
        node.obstacle_pose.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
