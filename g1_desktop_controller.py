import sys
import os
import math
import subprocess
import time

"""
TWO-PHASE ORIENTATION AUTOPILOT (COUNTER-CLOCKWISE CALIBRATION):
----------------------------------------------------------------
Room Grid: X increases RIGHT | Y increases FORWARD
Drone Yaw: 0° = Right | 90° = Forward | 180°/-180° = Left | -90° = Backwards (Standard Counter-Clockwise)

Robot Local Hardware Reality:
  - Negative vx walks FORWARD | Positive vx walks BACKWARD
  - Positive wz spins LEFT    | Negative wz spins RIGHT
"""

# Force local imports inside this directory
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import rclpy
from rclpy.node import Node
from pose_source import PoseSource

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
        self.max_yaw_speed = 0.40 # Safe turning speed cap (rad/s)
        
        # Track the active background process
        self.active_pub_process = None
        self.last_vx = 0.0
        self.last_vy = 0.0
        self.last_wz = 0.0

        # 5. Create the active 10Hz control loop timer (-r 10)
        self.timer = self.create_timer(0.1, self.control_loop)
        print(f"=== Autopilot active. Targeting coordinates -> X: {self.goal_x}m, Y: {self.goal_y}m ===\n")

    def control_loop(self):
        try:
            # Pulls raw (x, y, yaw) coordinates natively out of your pose_source pipeline
            x, y, yaw = self.pose_source.get_pose()
            
            # Calculate absolute position error vectors inside your specific room grid space
            error_room_x = self.goal_x - x  # positive = target further RIGHT
            error_room_y = self.goal_y - y  # positive = target further FORWARD
            distance_to_goal = math.sqrt(error_room_x**2 + error_room_y**2)
            
            vx = 0.0
            vy = 0.0
            wz = 0.0
            
            if distance_to_goal < 0.05:
                print(f"[STATUS] Target Reached! Standing still at ({x:.3f}, {y:.3f})")
                if self.active_pub_process is not None:
                    self.active_pub_process.terminate()
                
                stop_cmd = (
                    'cd ~/unitree_ros2 && source setup.sh && '
                    'ros2 topic pub -r 10 /cmd_vel geometry_msgs/msg/TwistStamped '
                    '"{header: {stamp: {sec: 0, nanosec: 0}, frame_id: \'base_link\'}, '
                    'twist: {linear: {x: 0.0, y: 0.0, z: 0.0}, angular: {x: 0.0, y: 0.0, z: 0.0}}}"'
                )
                subprocess.Popen(stop_cmd, shell=True, executable='/bin/bash', stdout=subprocess.DEVNULL)
                self.timer.cancel()
                return
            else:
                # =====================================================================
                # NEW ANGULAR HEADING CORRECTION (COUNTER-CLOCKWISE SPACING):
                # Your drone ring runs standard Counter-Clockwise (0=Right, 90=Forward).
                # To align your 90° Forward heading parameter with standard mathematical 0°,
                # we simply subtract 90 degrees (pi / 2.0 radians) from the drone's raw reading.
                adjusted_yaw = yaw - (math.pi / 2.0)
                
                # Determine absolute room path angle heading via atan2(Y, X)
                target_angle_room = math.atan2(error_room_y, error_room_x)
                
                # Calculate heading error and wrap between -pi and +pi
                yaw_error = target_angle_room - adjusted_yaw
                yaw_error = (yaw_error + math.pi) % (2 * math.pi) - math.pi
                # =====================================================================

                # PHASE 1: If misaligned by more than 10 degrees (0.17 rad), SPIN ON HEELS FIRST!
                if abs(yaw_error) > 0.17:
                    vx = 0.0
                    vy = 0.0
                    
                    raw_wz = yaw_error * self.kp_angular
                    wz = max(min(raw_wz, self.max_yaw_speed), -self.max_yaw_speed)
                    wz = round(wz, 2)
                    
                    print(f"[ALIGNING HEAD] Angle Error: {math.degrees(yaw_error):+.1f}° | Turning -> wz: {wz:+.2f}")
                
                # PHASE 2: Aligned! Stop spinning and march straight forward down its own nose
                else:
                    wz = 0.0
                    vy = 0.0
                    
                    # Target is directly forward, so distance error maps straight to linear vx
                    # Remapping hardware rule: negative vx drives physical forward strides on this machine
                    raw_vx = -distance_to_goal * self.kp_linear
                    vx = max(min(raw_vx, self.max_speed), -self.max_speed)

                    # Hard torque friction floor: force minimum 0.45 m/s or it won't pick up its boots
                    min_walk_threshold = 0.45
                    if -min_walk_threshold < vx < 0.0: vx = -min_walk_threshold
                    if 0.0 < vx < min_walk_threshold: vx = min_walk_threshold
                    
                    vx = round(vx, 2)
                    print(f"[MARCHING STRAIGHT] Left: {distance_to_goal:.2f}m | Marching -> vx: {vx:+.2f}")

            # Only refresh the backend terminal if the target parameters have changed
            if vx != self.last_vx or vy != self.last_vy or wz != self.last_wz:
                if self.active_pub_process is not None:
                    try:
                        self.active_pub_process.terminate()
                        self.active_pub_process.wait(timeout=0.05)
                    except:
                        pass

                # FORMATTING STRING FIX: Uses single quotes on outer text parameter array definitions
                terminal_command = (
                    f"cd ~/unitree_ros2 && "
                    f"source setup.sh && "
                    f"ros2 topic pub -r 10 /cmd_vel geometry_msgs/msg/TwistStamped "
                    f"'{{header: {{stamp: {{sec: 0, nanosec: 0}}, frame_id: \'base_link\'}}, "
                    f"twist: {{linear: {{x: {vx:.2f}, y: {vy:.2f}, z: 0.0}}, "
                    f"angular: {{x: 0.0, y: 0.0, z: {wz:.2f}}}}}}}'"
                )
                self.active_pub_process = subprocess.Popen(
                    terminal_command, 
                    shell=True, 
                    executable='/bin/bash',
                    stdout=subprocess.DEVNULL, 
                    stderr=sys.stderr
                )
                
                self.last_vx = vx
                self.last_vy = vy
                self.last_wz = wz

        except Exception as e:
            print(f"[LOOP ERROR] Autopilot loop failure: {str(e)}")

    def destroy_node(self):
        if self.active_pub_process is not None:
            self.active_pub_process.terminate()
            self.active_pub_process.wait()
        
        stop_command = (
            'cd ~/unitree_ros2 && source setup.sh && '
            'ros2 topic pub -1 /cmd_vel geometry_msgs/msg/TwistStamped '
            '"{header: {stamp: {sec: 0, nanosec: 0}, frame_id: \'base_link\'}, '
            'twist: {linear: {x: 0.0, y: 0.0, z: 0.0}, angular: {x: 0.0, y: 0.0, z: 0.0}}}"'
        )
        subprocess.Popen(stop_command, shell=True, executable='/bin/bash', stdout=subprocess.DEVNULL)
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
