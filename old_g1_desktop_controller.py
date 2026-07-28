#!/usr/bin/env python4
"""Turn-then-walk autopilot for the G1: face the goal, then walk straight to it.

Usage:  python3 g1_turn_walk_autopilot.py <goal_x> <goal_y>

Pairs with the g1_velocity C++ gateway node:
  - g1_velocity clamps velocities and runs a 500 ms watchdog. Whenever this
    script stops publishing (arrival, pose failure, Ctrl-C, crash), the
    gateway issues StopMove. Silence == stop, so there is no shutdown burst
    and no "stream zeros forever" logic here.

Frames:
  - Pose (x, y, yaw) is in the ROOM frame from the head-mounted Crazyflie
    (yaw: 0 = +X/right, pi/2 = +Y/forward, CCW-positive).
  - The robot's forward axis may not match the drone's yaw zero. Calibrate
    MOUNT_YAW_OFFSET_RAD once: command pure forward (vx 0.1) for ~2 s, then
    offset = atan2(dy, dx) of the traveled path minus the reported yaw.
"""

import math
import sys
import time

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import TwistStamped

from pose_source import PoseSource

MOUNT_YAW_OFFSET_RAD = 0.0

KP_LINEAR = 0.3        # m/s per meter of remaining distance
KP_ANGULAR = 0.6       # rad/s per rad of heading error
MAX_SPEED = 0.6        # must exceed MIN_SPEED; g1_velocity clamps at 0.7
MAX_YAW_SPEED = 0.7    # below g1_velocity's max_vyaw clamp (0.8)
# Hardware-observed deadband: below ~0.5 the G1's gait generator doesn't
# trigger stepping -- the robot just leans. Commands are floored here, which
# makes the approach effectively bang-bang (0.5 or stop). If your
# g1_loco_client exposes a continuous-gait / balance-mode call, enable it in
# g1_velocity and these floors can drop to ~0.05.
MIN_SPEED = 0.5
MIN_YAW_SPEED = 0.5

ALIGN_TOL_RAD = math.radians(10.0)   # enter MARCH inside this
DRIFT_TOL_RAD = math.radians(25.0)   # fall back to ALIGN outside this
GOAL_TOL_M = 0.20
ARRIVE_TICKS = 5
RATE_HZ = 10.0


def clamp_with_floor(value, floor, ceiling):
    v = max(-ceiling, min(ceiling, value))
    if 0.0 < v < floor:
        return floor
    if -floor < v < 0.0:
        return -floor
    return v


class G1TurnWalkAutopilot(Node):
    def __init__(self, goal_x, goal_y):
        super().__init__('g1_turn_walk_autopilot')
        self.goal_x = goal_x
        self.goal_y = goal_y

        self.pose_source = PoseSource()
        self.pose_source.connect()
        time.sleep(0.5)
        self.pose_source.calibrate(known_room_frame_heading_rad=0.0,
                                   current_imu_yaw_rad=0.0)

        self.state = 'ALIGN'
        self.arrived_ticks = 0

        self.cmd_pub = self.create_publisher(TwistStamped, '/cmd_vel', 10)
        self.timer = self.create_timer(1.0 / RATE_HZ, self.control_loop)
        self.get_logger().info(
            f'Targeting ({self.goal_x:.2f}, {self.goal_y:.2f})')

    def publish(self, vx, wz):
        msg = TwistStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'base_link'
        msg.twist.linear.x = vx
        msg.twist.angular.z = wz
        self.cmd_pub.publish(msg)

    def control_loop(self):
        try:
            x, y, yaw = self.pose_source.get_pose()
        except Exception as e:  # noqa: BLE001
            # Publish nothing: the g1_velocity watchdog stops the robot.
            self.get_logger().error(f'Pose read failed: {e}')
            return

        ex = self.goal_x - x
        ey = self.goal_y - y
        dist = math.hypot(ex, ey)

        # Arrival: go quiet while confirming. The watchdog halts the robot
        # within 500 ms; if this was a glitchy pose sample, control resumes
        # from a standing stop, which is always safe.
        if dist < GOAL_TOL_M:
            self.arrived_ticks += 1
            if self.arrived_ticks >= ARRIVE_TICKS:
                self.get_logger().info(
                    f'Arrived at ({x:.2f}, {y:.2f}), dist {dist:.2f} m.')
                self.timer.cancel()
                raise SystemExit
            self.get_logger().info(
                f'In arrival radius ({dist:.2f} m), confirming '
                f'{self.arrived_ticks}/{ARRIVE_TICKS}')
            return
        self.arrived_ticks = 0

        heading = yaw + MOUNT_YAW_OFFSET_RAD
        target_angle = math.atan2(ey, ex)
        yaw_error = (target_angle - heading + math.pi) % (2 * math.pi) - math.pi

        if self.state == 'ALIGN':
            if abs(yaw_error) <= ALIGN_TOL_RAD:
                self.get_logger().info(
                    f'Heading locked ({math.degrees(yaw_error):+.1f} deg), '
                    f'marching.')
                self.state = 'MARCH'
                self.publish(0.0, 0.0)
                return
            wz = clamp_with_floor(KP_ANGULAR * yaw_error,
                                  MIN_YAW_SPEED, MAX_YAW_SPEED)
            self.get_logger().info(
                f'ALIGN err {math.degrees(yaw_error):+.1f} deg -> wz {wz:+.2f}',
                throttle_duration_sec=1.0)
            self.publish(0.0, wz)
        else:  # MARCH
            if abs(yaw_error) > DRIFT_TOL_RAD:
                self.get_logger().info(
                    f'Drifted {math.degrees(yaw_error):+.1f} deg, re-aligning.')
                self.state = 'ALIGN'
                self.publish(0.0, 0.0)
                return
            vx = clamp_with_floor(KP_LINEAR * dist, MIN_SPEED, MAX_SPEED)
            self.get_logger().info(
                f'MARCH dist {dist:.2f} m -> vx {vx:+.2f}',
                throttle_duration_sec=1.0)
            self.publish(vx, 0.0)


def main():
    if len(sys.argv) < 3:
        print('Usage: python3 g1_turn_walk_autopilot.py <goal_x> <goal_y>')
        return
    rclpy.init()
    node = G1TurnWalkAutopilot(float(sys.argv[1]), float(sys.argv[2]))
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, SystemExit):
        pass
    finally:
        node.pose_source.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
