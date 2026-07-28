#!/usr/bin/env python3
"""Patrol demo: the G1 walks to a waypoint, arrives, then walks to the next
one, cycling forever -- for standing demos where the robot should keep
moving instead of stopping after a single goal.

Reuses G1TurnWalkAutopilot from g1_desktop_controller.py unchanged: same
turn-then-walk state machine, same obstacle-avoidance CBF filter, same
stale-pose watchdog. The only difference is what happens on arrival --
patrol mode re-points goal_x/goal_y at the next waypoint instead of exiting.

Usage:
    python3 g1_patrol_demo.py <x1> <y1> <x2> <y2> [<x3> <y3> ...] [--once] [--log-csv path]

Example -- a triangle patrol between three room-frame points:
    python3 g1_patrol_demo.py 0.0 3.0  1.5 1.5  -1.5 1.5

Ctrl-C stops it; the g1_velocity watchdog then issues StopMove as soon as
this process stops publishing.
"""
import argparse
import sys

import rclpy

from g1_desktop_controller import G1TurnWalkAutopilot


def parse_waypoints(coords):
    if len(coords) < 4 or len(coords) % 2 != 0:
        raise ValueError(
            'Need at least 2 waypoints (4 numbers: x1 y1 x2 y2 ...), '
            f'got {len(coords)} values.')
    nums = [float(c) for c in coords]
    return list(zip(nums[0::2], nums[1::2]))


def main():
    ap = argparse.ArgumentParser(
        usage='python3 g1_patrol_demo.py <x1> <y1> <x2> <y2> [...] [--once] [--log-csv PATH]')
    ap.add_argument('coords', nargs='+',
                     help='waypoint coordinates: x1 y1 x2 y2 ...')
    ap.add_argument('--once', action='store_true',
                     help='walk the waypoint list once and stop, instead of looping forever')
    ap.add_argument('--log-csv', default=None,
                     help='optional trajectory CSV log path (see g1_desktop_controller.py)')
    args = ap.parse_args()

    try:
        waypoints = parse_waypoints(args.coords)
    except ValueError as e:
        print(f'error: {e}', file=sys.stderr)
        sys.exit(1)

    print(f'Patrolling {len(waypoints)} waypoints '
          f'{"once" if args.once else "(looping forever)"}: {waypoints}')

    rclpy.init()
    node = G1TurnWalkAutopilot(
        waypoints[0][0], waypoints[0][1],
        waypoints=waypoints, patrol=not args.once, log_csv=args.log_csv)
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
