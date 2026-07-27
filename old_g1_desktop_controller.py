import sys
import os
import math
import time

"""
TWO-PHASE ORIENTATION AUTOPILOT (COUNTER-CLOCKWISE CALIBRATION):
----------------------------------------------------------------
Room Grid: X increases RIGHT | Y increases FORWARD
Drone Yaw: 0° = Right | 90° = Forward | 180°/-180° = Left | -90° = Backwards (Standard Counter-Clockwise)

Robot Local Hardware Reality:
  - Positive vx walks FORWARD | Negative vx walks BACKWARD
  - Positive wz spins LEFT    | Negative wz spins RIGHT
"""

# Force local imports inside this directory
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import TwistStamped
from pose_source import PoseSource

# On shutdown, hold zero velocity on the wire for this long (0.5 s at 20 Hz)
# so the stop survives DDS teardown.
STOP_BURST_COUNT = 10
STOP_BURST_PERIOD_S = 0.05

class G1OrientedAutopilot(Node):
    def __init__(self, target_x, target_y):
        super().__init__('g1_oriented_autopilot')
        print("\n=== Initializing G1 Oriented Face-Forward Autopilot ===")

        # 1. Connect to your local Crazyradio USB dongle
        self.pose_source = PoseSource()
        self.pose_source.connect()
        print("[DEBUG] Crazyradio Dongle link verified and active!")

        # 2. Setup baseline calibration (Kept flat to avoid double-offset arithmetic bugs)
        time.sleep(0.5)
        self.pose_source.calibrate(known_room_frame_heading_rad=0.0, current_imu_yaw_rad=0.0)

        # 3. Capture target coordinates from terminal arguments
        self.goal_x = float(target_x)
        self.goal_y = float(target_y)

        # 4. Controller Speed Parameters
        self.kp_linear = 0.3   # Lowered parameter to prevent sudden head vibrations and shield drone EKF
        self.kp_angular = 0.6  # Turning speed multiplier
        self.max_speed = 0.80  # Linear velocity boundary ceiling
        self.max_yaw_speed = 0.70 # Safe turning speed cap (rad/s)
        self.min_command_threshold = 0.5  # below this, the robot doesn't move at all (vx/vy/wz)

        # Hysteresis so ALIGN/MARCH don't chatter into each other right at one shared
        # threshold: align_tolerance_rad to *enter* MARCH, a wider drift_tolerance_rad
        # before falling back to ALIGN once already marching.
        self.align_tolerance_rad = math.radians(10.0)
        self.drift_tolerance_rad = math.radians(25.0)
        self.state = 'ALIGN'

        # Arrival radius: widened from 0.05m -- at the min_command_threshold floor
        # (0.5 m/s) and 10Hz control loop, the robot covers ~0.05m per tick, so a
        # 0.05m tolerance was barely wider than a single step and inside the pose
        # noise floor measured by check_lighthouse_health.py.
        self.goal_tolerance_m = 0.20
        # A single glitchy pose sample (bad Lighthouse fix) can read as "arrived"
        # for one tick even when nowhere near the goal -- require the condition to
        # hold for several consecutive ticks before trusting it.
        self.arrival_confirm_ticks = 5
        self._consecutive_arrived_ticks = 0

        # The twist currently being streamed to the robot. The control loop only ever
        # changes this value; a separate timer keeps putting it on the wire, so there is
        # never more than one process/publisher able to drive /cmd_vel.
        self.command = (0.0, 0.0, 0.0)

        # 5. One long-lived publisher, and a 10 Hz timer that never stops feeding it.
        # The G1 holds the last velocity it received when /cmd_vel goes quiet, so any
        # silent gap means the robot keeps walking. Publishing unconditionally -- even
        # after arrival -- is what guarantees the stop actually lands.
        self.cmd_pub = self.create_publisher(TwistStamped, '/cmd_vel', 10)
        self.publish_timer = self.create_timer(0.1, self.publish_command)

        # 6. Create the active 10Hz control loop timer
        self.timer = self.create_timer(0.1, self.control_loop)
        print(f"=== Autopilot active. Targeting coordinates -> X: {self.goal_x}m, Y: {self.goal_y}m ===\n")

    def _twist_msg(self, vx, vy, wz):
        msg = TwistStamped()
        # A real timestamp, not a hardcoded zero -- a receiver that age-checks the
        # header would reject every message otherwise.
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
        """Put the current twist on /cmd_vel. Runs at 10 Hz for the life of the node,
        including after the goal is reached, so the stream is never interrupted."""
        self.cmd_pub.publish(self._twist_msg(*self.command))

    def _publish(self, vx, vy, wz):
        """Set the twist the publisher timer will stream from now on."""
        self.command = (vx, vy, wz)

    def control_loop(self):
        try:
            # Pulls raw (x, y, yaw) coordinates natively out of your pose_source pipeline
            x, y, yaw = self.pose_source.get_pose()

            # Calculate absolute position error vectors inside your specific room grid space
            error_room_x = self.goal_x - x  # positive = target further RIGHT
            error_room_y = self.goal_y - y  # positive = target further FORWARD
            distance_to_goal = math.sqrt(error_room_x**2 + error_room_y**2)

            if distance_to_goal < self.goal_tolerance_m:
                # Stop immediately on first crossing into the arrival radius -- don't
                # keep marching at full speed while waiting to confirm, or a real
                # arrival would overshoot well past the tolerance zone during the wait.
                self._consecutive_arrived_ticks += 1
                self._publish(0.0, 0.0, 0.0)
                if self._consecutive_arrived_ticks < self.arrival_confirm_ticks:
                    print(f"[STATUS] Within arrival radius ({distance_to_goal:.2f}m) -- "
                          f"confirming ({self._consecutive_arrived_ticks}/{self.arrival_confirm_ticks})")
                    return
                print(f"[STATUS] Target Reached! Standing still at ({x:.3f}, {y:.3f})")
                self.timer.cancel()
                return
            else:
                # A single glitchy sample that read "arrived" but wasn't -- the reset
                # below means normal ALIGN/MARCH control resumes from a standing stop,
                # which is always safe.
                self._consecutive_arrived_ticks = 0

            # =====================================================================
            # pose_source.get_pose() already returns yaw in standard atan2 convention
            # (0=+X/right, 90=+Y/forward, CCW-positive) -- no further offset needed.
            adjusted_yaw = yaw

            # Determine absolute room path angle heading via atan2(Y, X)
            target_angle_room = math.atan2(error_room_y, error_room_x)

            # Calculate heading error and wrap between -pi and +pi
            yaw_error = target_angle_room - adjusted_yaw
            yaw_error = (yaw_error + math.pi) % (2 * math.pi) - math.pi
            # =====================================================================

            # PHASE 1 (ALIGN): spin in place until pointed at the goal within align_tolerance_rad.
            if self.state == 'ALIGN':
                if abs(yaw_error) <= self.align_tolerance_rad:
                    # Aimed at the goal. Stop this tick so the spin settles, then
                    # start marching on the next one.
                    print(f"[ALIGN] Heading locked (error {math.degrees(yaw_error):+.1f}°). "
                          f"Switching to MARCH.")
                    self.state = 'MARCH'
                    self._publish(0.0, 0.0, 0.0)
                    return

                raw_wz = yaw_error * self.kp_angular
                wz = max(min(raw_wz, self.max_yaw_speed), -self.max_yaw_speed)

                # Hard torque friction floor: below this the robot won't actually spin
                if -self.min_command_threshold < wz < 0.0: wz = -self.min_command_threshold
                if 0.0 < wz < self.min_command_threshold: wz = self.min_command_threshold

                wz = round(wz, 2)
                print(f"[ALIGNING HEAD] Angle Error: {math.degrees(yaw_error):+.1f}° | Turning -> wz: {wz:+.2f}")
                self._publish(0.0, 0.0, wz)

            # PHASE 2 (MARCH): walk straight until drifted off by more than drift_tolerance_rad.
            else:
                if abs(yaw_error) > self.drift_tolerance_rad:
                    print(f"[MARCH] Off course by {math.degrees(yaw_error):+.1f}° -- "
                          f"stopping to re-align.")
                    self.state = 'ALIGN'
                    self._publish(0.0, 0.0, 0.0)
                    return

                # Target is directly forward, so distance error maps straight to linear vx
                # Positive vx drives physical forward strides on this machine
                raw_vx = distance_to_goal * self.kp_linear
                vx = max(min(raw_vx, self.max_speed), -self.max_speed)

                # Hard torque friction floor: below this the robot won't pick up its boots
                if -self.min_command_threshold < vx < 0.0: vx = -self.min_command_threshold
                if 0.0 < vx < self.min_command_threshold: vx = self.min_command_threshold

                vx = round(vx, 2)
                print(f"[MARCHING STRAIGHT] Left: {distance_to_goal:.2f}m | Marching -> vx: {vx:+.2f}")
                self._publish(vx, 0.0, 0.0)

        except Exception as e:
            print(f"[LOOP ERROR] Autopilot loop failure: {str(e)}")
            # The publisher keeps streaming whatever was last commanded, so an
            # exception (dropped radio link, cflib error) would otherwise leave the
            # robot walking indefinitely while this handler just prints at 10 Hz.
            self._publish(0.0, 0.0, 0.0)

    def destroy_node(self):
        """Command a stop and keep publishing it long enough to be delivered before
        the process exits. A single parting message can be lost to DDS teardown."""
        self._publish(0.0, 0.0, 0.0)
        print("[SHUTDOWN] Streaming zero velocity...")
        for _ in range(STOP_BURST_COUNT):
            self.publish_command()
            time.sleep(STOP_BURST_PERIOD_S)

        self.pose_source.close()
        super().destroy_node()

def main(args=None):
    if len(sys.argv) < 3:
        print("\n❌ Error: Missing target coordinates!")
        print("Usage: python3 g1_desktop_controller.py <target_x> <target_y>\n")
        return

    # Extract target values safely from command line index parameters
    tx = sys.argv[1]
    ty = sys.argv[2]

    rclpy.init(args=args)
    node = G1OrientedAutopilot(target_x=tx, target_y=ty)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        print("\n[EMERGENCY STOP] Stopping node via user signal.")
    finally:
        if rclpy.ok():
            node.destroy_node()
            rclpy.shutdown()

if __name__ == '__main__':
    main()
