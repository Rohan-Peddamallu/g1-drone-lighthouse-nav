#!/usr/bin/env python3
"""
test_cmd_vel_wz_sign.py

Isolated sanity check for the wz sign convention, using the EXACT same publish
path g1_desktop_controller.py uses (an in-process rclpy publisher streaming
TwistStamped on /cmd_vel at 10 Hz) -- not the direct LocoClient.SetVelocity()
path that set_velocity.py exercises, since that's a different code path and
wouldn't prove anything about the ROS bridge this controller actually goes
through.

Sends ONLY a fixed wz (vx=vy=0) for a fixed duration, printing the Crazyflie's
raw yaw before/during/after so you can directly correlate:
  (a) which way the robot physically turns (watch it), and
  (b) which way the logged yaw number moves,
against g1_desktop_controller.py's documented convention:
    Positive wz spins LEFT | Negative wz spins RIGHT
    Drone Yaw: 0=Right, 90=Forward, 180=Left, -90=Backward (CCW-positive)
    -> if wz is negative (spin right) and yaw is CCW-positive, yaw should DECREASE.

Requires the same environment as g1_desktop_controller.py:
    source /opt/ros/humble/setup.bash && source ~/unitree_ros2/setup.sh
    python3 test_cmd_vel_wz_sign.py -0.5 3.0

Usage:
    python3 test_cmd_vel_wz_sign.py <wz> <duration_s>
"""
import sys
import os
import math
import time

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import TwistStamped
from pose_source import PoseSource

STOP_BURST_COUNT = 10
STOP_BURST_PERIOD_S = 0.05


class WzSignTest(Node):
    def __init__(self, wz, duration_s):
        super().__init__('wz_sign_test')
        self.wz = wz
        self.duration_s = duration_s

        self.pose_source = PoseSource()
        self.pose_source.connect()
        time.sleep(0.5)

        self.command = (0.0, 0.0, 0.0)
        self.cmd_pub = self.create_publisher(TwistStamped, '/cmd_vel', 10)
        self.publish_timer = self.create_timer(0.1, self.publish_command)

        self.start_yaw = None
        self.start_time = None
        self.timer = self.create_timer(0.1, self.tick)

        print(f"\n=== wz sign test: commanding wz={wz:+.2f} rad/s for {duration_s:.1f}s ===")
        print("WARNING: this sends a live velocity command. Make sure the area is clear.")
        print("Watch the robot and compare against the printed yaw direction.\n")

    def _twist_msg(self, vx, vy, wz):
        msg = TwistStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'base_link'
        msg.twist.linear.x = vx
        msg.twist.linear.y = vy
        msg.twist.linear.z = 0.0
        msg.twist.angular.x = 0.0
        msg.twist.angular.y = 0.0
        msg.twist.angular.z = wz
        return msg

    def publish_command(self):
        self.cmd_pub.publish(self._twist_msg(*self.command))

    def tick(self):
        _, _, yaw = self.pose_source.get_pose()

        if self.start_yaw is None:
            self.start_yaw = yaw
            self.start_time = time.time()
            print(f"[START] yaw={math.degrees(yaw):+.1f}°  commanding wz={self.wz:+.2f}")
            self.command = (0.0, 0.0, self.wz)
            return

        elapsed = time.time() - self.start_time
        delta_deg = math.degrees(((yaw - self.start_yaw + math.pi) % (2 * math.pi)) - math.pi)
        print(f"[t={elapsed:4.1f}s] yaw={math.degrees(yaw):+.1f}°  "
              f"delta_from_start={delta_deg:+.1f}°")

        if elapsed >= self.duration_s:
            print(f"\n[STOP] final delta_from_start={delta_deg:+.1f}° over {elapsed:.1f}s "
                  f"commanding wz={self.wz:+.2f}")
            expected = "INCREASE (CCW/left)" if self.wz > 0 else "DECREASE (CW/right)"
            print(f"[EXPECTED per docstring] yaw should {expected}")
            print(f"[ACTUAL] yaw {'increased' if delta_deg > 0 else 'decreased'} "
                  f"by {abs(delta_deg):.1f}°")
            match = (self.wz > 0 and delta_deg > 0) or (self.wz < 0 and delta_deg < 0)
            print(f"[RESULT] sign convention {'MATCHES' if match else 'DOES NOT MATCH'} "
                  f"the documented convention")
            self.command = (0.0, 0.0, 0.0)
            self.timer.cancel()
            self._done = True

    def destroy_node(self):
        self.command = (0.0, 0.0, 0.0)
        print("[SHUTDOWN] Streaming zero velocity...")
        for _ in range(STOP_BURST_COUNT):
            self.publish_command()
            time.sleep(STOP_BURST_PERIOD_S)
        self.pose_source.close()
        super().destroy_node()


def main():
    if len(sys.argv) < 3:
        print("Usage: python3 test_cmd_vel_wz_sign.py <wz> <duration_s>")
        print("Example: python3 test_cmd_vel_wz_sign.py -0.5 3.0")
        return

    wz = float(sys.argv[1])
    duration_s = float(sys.argv[2])

    rclpy.init()
    node = WzSignTest(wz, duration_s)
    try:
        while rclpy.ok() and not getattr(node, '_done', False):
            rclpy.spin_once(node, timeout_sec=0.1)
    except KeyboardInterrupt:
        print("\n[EMERGENCY STOP] Stopping via user signal.")
    finally:
        if rclpy.ok():
            node.destroy_node()
            rclpy.shutdown()


if __name__ == '__main__':
    main()
