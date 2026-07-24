import sys
import os
import math
import time

"""
TURN-THEN-GO AUTOPILOT
-----------------------------------------------------------------------------
Two-phase state machine, no proportional control:
    ALIGN -- spin in place at a fixed +/-0.70 rad/s until the heading points at
             the goal, then stop.
    DRIVE -- walk straight at a fixed 0.50 m/s until within the arrival radius.
If heading drifts too far while driving, it drops back to ALIGN and re-aims.

LAUNCHING
-----------------------------------------------------------------------------
/cmd_vel is published in-process, so this must run under an interpreter that has
BOTH rclpy and cflib. On this machine that is the system Python 3.10 with the
ROS environment sourced -- NOT `python3` (a uv-managed 3.12 that cannot import
rclpy) and NOT ./.venv:

    source /opt/ros/humble/setup.bash && source ~/unitree_ros2/setup.sh
    /usr/bin/python3 g1_desktop_controller.py <target_x> <target_y>

Note that ~/unitree_ros2/setup.sh has its `source /opt/ros/humble/setup.bash`
line commented out, so Humble must be sourced first as shown above.

-----------------------------------------------------------------------------
Room Grid: +X increases RIGHT | +Y increases FORWARD into the room.
Drone Yaw (stateEstimateZ / stateEstimate.yaw, standard CCW convention):
    0°  = Facing Right
    90° = Facing Forward
    180° / -180° = Facing Left
    -90° = Facing Backward
Because this frame already matches math.atan2()'s convention (0° along +X,
increasing CCW toward +Y), the heading error is computed directly against
math.atan2(dy, dx) with no additional rotation offset.

Robot Local Kinematics (ROS 2 /cmd_vel, standard REP-103 body frame):
    +vx walks FORWARD   | -vx walks BACKWARD
    +vy sidesteps LEFT  | -vy sidesteps RIGHT
    +wz spins LEFT/CCW  | -wz spins RIGHT/CW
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

class G1TurnThenGoAutopilot(Node):
    def __init__(self, target_x, target_y):
        super().__init__('g1_turn_then_go_autopilot')
        print("\n=== Initializing G1 Turn-Then-Go Autopilot ===")

        print("WARNING: this sends live velocity commands with no obstacle avoidance.")
        print("Make sure the area around the robot is clear.")
        # 1. Connect to your local Crazyradio USB dongle
        self.pose_source = PoseSource()
        self.pose_source.connect()
        print("[DEBUG] Crazyradio Dongle link verified and active!")

        # 2. Setup baseline calibration
        time.sleep(0.5)
        self.pose_source.calibrate(known_room_frame_heading_rad=0.0, current_imu_yaw_rad=0.0)

        # 3. Capture target coordinates from terminal arguments
        self.goal_x = float(target_x)
        self.goal_y = float(target_y)

        # 4. Fixed command magnitudes. These are the mechanical friction floors --
        # below them the ankle/foot static friction can keep the robot from moving
        # at all -- so they double as the only speeds this controller ever sends.
        self.walk_speed = 0.50   # m/s, forward only
        self.turn_speed = 0.70   # rad/s, in-place spin

        # Arrival radius: inside this the goal counts as reached.
        self.goal_tolerance_m = 0.20

        # Heading gates (hysteresis so the two phases don't chatter into each other):
        #   within align_tolerance  -> heading is good enough, start walking
        #   beyond  drift_tolerance -> drifted too far while walking, go re-aim
        self.align_tolerance_rad = math.radians(10.0)
        self.drift_tolerance_rad = math.radians(25.0)

        # Current phase: 'ALIGN' (spin in place) or 'DRIVE' (walk straight).
        self.state = 'ALIGN'

        # Crazyflie logs position at period_in_ms=10 (100 Hz); if we haven't seen a fresh
        # sample in this long, the radio link or Lighthouse fix has dropped -- stop rather
        # than act on stale (x, y, yaw).
        self.pose_stale_timeout_s = 0.5

        # The twist currently being streamed to the robot. The control loop only ever
        # changes this value; a separate timer keeps putting it on the wire.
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
            pose_age = self.pose_source.pose_age_s()
            if pose_age > self.pose_stale_timeout_s:
                print(f"[SAFETY] Lighthouse pose is stale ({pose_age:.2f}s old) -- "
                      f"stopping instead of acting on outdated position.")
                # Re-aim once the fix comes back -- the heading may have moved while blind.
                self.state = 'ALIGN'
                self._publish(0.0, 0.0, 0.0)
                return

            x, y, yaw = self.pose_source.get_pose()

            # Calculate absolute position error vectors inside your specific room grid space
            error_room_x = self.goal_x - x
            error_room_y = self.goal_y - y
            distance_to_goal = math.sqrt(error_room_x**2 + error_room_y**2)

            if distance_to_goal < self.goal_tolerance_m:
                print(f"[STATUS] Target Reached! Standing still at ({x:.3f}, {y:.3f})")
                self._publish(0.0, 0.0, 0.0)
                self.timer.cancel()
                return

            # =====================================================================
            # HEADING ERROR
            # Drone yaw is already expressed in the same frame as atan2(dy, dx)
            # (0deg=+X/right, 90deg=+Y/forward, CCW-positive), so no extra
            # rotation offset is applied here -- compare directly.
            # Positive yaw_error means the goal is CCW of the current heading, so a
            # positive (CCW/left) wz corrects it. Matches +wz = spin left directly.
            target_angle_room = math.atan2(error_room_y, error_room_x)
            yaw_error = target_angle_room - yaw
            yaw_error = (yaw_error + math.pi) % (2 * math.pi) - math.pi
            # =====================================================================

            vx = 0.0
            vy = 0.0  # Strict zero to bypass sideways crabbing entirely
            wz = 0.0

            if self.state == 'ALIGN':
                if abs(yaw_error) <= self.align_tolerance_rad:
                    # Aimed at the goal. Command a full stop this tick so the spin
                    # settles, then start walking on the next one.
                    print(f"[ALIGN] Heading locked at {math.degrees(yaw):+.1f}° "
                          f"(error {math.degrees(yaw_error):+.1f}°). Switching to DRIVE.")
                    self.state = 'DRIVE'
                    self._publish(0.0, 0.0, 0.0)
                    return

                # Fixed-magnitude spin, direction only from the sign of the error.
                wz = self.turn_speed if yaw_error > 0.0 else -self.turn_speed
                print(f"[ALIGN] Drone Yaw: {math.degrees(yaw):+.1f}° | "
                      f"Target Heading: {math.degrees(target_angle_room):+.1f}° | "
                      f"Error: {math.degrees(yaw_error):+.1f}° | Sending -> wz: {wz:+.2f}")

            else:  # DRIVE
                if abs(yaw_error) > self.drift_tolerance_rad:
                    # Drifted off the line. Stop, then re-aim on the next tick.
                    print(f"[DRIVE] Off course by {math.degrees(yaw_error):+.1f}° -- "
                          f"stopping to re-align.")
                    self.state = 'ALIGN'
                    self._publish(0.0, 0.0, 0.0)
                    return

                vx = self.walk_speed
                print(f"[DRIVE] Dist Left: {distance_to_goal:.2f}m | "
                      f"Drone Yaw: {math.degrees(yaw):+.1f}° | "
                      f"Error: {math.degrees(yaw_error):+.1f}° | Sending -> vx: {vx:+.2f}")

            # Only refresh the backend publisher if the commanded twist changed
            self._publish(vx, vy, wz)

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
        print("Usage: /usr/bin/python3 g1_desktop_controller.py <target_x> <target_y>")
        print("       (after: source /opt/ros/humble/setup.bash && source ~/unitree_ros2/setup.sh)\n")
        return

    tx = sys.argv[1]
    ty = sys.argv[2]

    rclpy.init(args=args)
    node = G1TurnThenGoAutopilot(target_x=tx, target_y=ty)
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

