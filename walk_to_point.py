"""
walk_to_point.py

Simplest possible end-to-end test: read the G1's pose from the Crazyflie/Lighthouse
setup (pose_source.py), steer toward a fixed (x, y) goal with a plain proportional
controller, and publish the resulting velocity as a geometry_msgs/Twist on the
'g1_cmd_vel' ROS2 topic — which the C++ g1_cmd_vel_subscriber node picks up and
turns into a real client_.SetVelocity(...) call on the G1.

No PPO, no PNCBF filter here on purpose. This tests the plumbing (pose -> steering
-> ROS2 -> SetVelocity -> real robot motion) in isolation, before adding the learned
policy and safety filter on top of the same publish_velocity() call.

RUN THIS WITH PLAIN SYSTEM PYTHON 3.10, NOT THE (g1) VENV:
    source /opt/ros/humble/setup.bash
    python3 walk_to_point.py

Make sure the C++ subscriber is already running in another terminal first:
    ros2 run <your_package> g1_cmd_vel_subscriber

SAFETY: run this with the robot suspended on the gantry the first several times.
Confirm the commanded direction visually matches what it should before letting it
walk freely on the ground.
"""

import argparse
import math
import time

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist

from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_

from pose_source import PoseSource

# --- config -----------------------------------------------------------------

GOAL_X, GOAL_Y = 2.0, 1.0      # fixed target in the drone's tracked frame (meters)
GOAL_TOLERANCE = 0.2           # stop when within this many meters of the goal

MAX_SPEED = 0.5                # m/s -- keep well under the G1's real max for a first test
MAX_OMEGA = 0.6                # rad/s

K_LIN = 0.5                    # forward speed gain (per meter of remaining distance)
K_ANG = 2.0                    # turn-rate gain (per radian of heading error)

CONTROL_HZ = 10.0
CONTROL_DT = 1.0 / CONTROL_HZ

CMD_VEL_TOPIC = "g1_cmd_vel"

# Known room-frame heading (radians) the robot is physically facing at the
# moment calibration happens below. 0.0 = however you define "facing +x".
# Point the robot in that direction before running this script.
CALIBRATION_ROOM_HEADING_RAD = 0.0

IMU_WAIT_TIMEOUT_S = 10.0


# --- G1 IMU yaw ---------------------------------------------------------------
# Same rt/lowstate DDS subscription as g1_goal_reach.py / check_g1_imu.py:
# imu_yaw = msg.imu_state.rpy[2], fire-and-forget cached by a callback.

class G1State:
    def __init__(self):
        self.imu_yaw = None

    def low_state_callback(self, msg: LowState_):
        self.imu_yaw = msg.imu_state.rpy[2]


def wait_for_first_imu_sample(g1_state, timeout=IMU_WAIT_TIMEOUT_S):
    start = time.time()
    while g1_state.imu_yaw is None:
        if time.time() - start > timeout:
            raise RuntimeError(
                "Timed out waiting for the first G1 IMU sample on rt/lowstate. "
                "Check the network interface passed to ChannelFactoryInitialize "
                "and that the robot is powered on and publishing."
            )
        time.sleep(0.05)


# --- steering -----------------------------------------------------------------

def steer_to_point(x, y, theta, goal_x, goal_y):
    """Proportional controller: (pose, goal) -> (vx, omega, dist_to_goal).

    Same bearing convention as goal_reach_env.py's _bearing_to(): angle from the
    agent's current heading to the target, wrapped to [-pi, pi].
    """
    dx, dy = goal_x - x, goal_y - y
    dist = math.hypot(dx, dy)

    bearing = math.atan2(dy, dx) - theta
    bearing = math.atan2(math.sin(bearing), math.cos(bearing))  # wrap to [-pi, pi]

    vx = min(K_LIN * dist, MAX_SPEED)
    omega = max(-MAX_OMEGA, min(K_ANG * bearing, MAX_OMEGA))
    return vx, omega, dist


# --- ROS2 publisher -----------------------------------------------------------

class VelocityPublisher(Node):
    def __init__(self):
        super().__init__("pncbf_velocity_publisher")
        self.pub = self.create_publisher(Twist, CMD_VEL_TOPIC, 10)

    def send(self, vx, vy, omega):
        msg = Twist()
        msg.linear.x = float(vx)
        msg.linear.y = float(vy)
        msg.angular.z = float(omega)
        self.pub.publish(msg)


# --- main loop ------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("network_interface", help=(
        "Network interface the G1 is reachable on, e.g. enx00e04c682128. "
        "Same one used in g1_goal_reach.py -- check `ip a` if unsure."
    ))
    args = ap.parse_args()

    # --- DDS: subscribe to the G1's rt/lowstate for IMU yaw ---
    ChannelFactoryInitialize(0, args.network_interface)
    g1_state = G1State()
    lowstate_subscriber = ChannelSubscriber("rt/lowstate", LowState_)
    lowstate_subscriber.Init(g1_state.low_state_callback, 10)

    print("Waiting for first G1 IMU sample...")
    wait_for_first_imu_sample(g1_state)
    print(f"Got IMU yaw: {g1_state.imu_yaw:+.3f} rad")

    # --- ROS2: publisher for the velocity bridge ---
    rclpy.init()
    node = VelocityPublisher()

    # --- Lighthouse pose, fused with the G1's IMU yaw ---
    pose = PoseSource()
    pose.connect()

    # One-time calibration: point the robot at CALIBRATION_ROOM_HEADING_RAD
    # before running this script.
    pose.calibrate(CALIBRATION_ROOM_HEADING_RAD, g1_state.imu_yaw)

    print(f"Walking to ({GOAL_X}, {GOAL_Y}). Ctrl+C to abort.")

    try:
        step = 0
        while rclpy.ok():
            x, y, theta = pose.get_pose(g1_state.imu_yaw)
            vx, omega, dist = steer_to_point(x, y, theta, GOAL_X, GOAL_Y)

            if dist < GOAL_TOLERANCE:
                print(f"Reached goal (dist={dist:.3f} m). Stopping.")
                node.send(0.0, 0.0, 0.0)
                break

            node.send(vx, 0.0, omega)

            if step % 10 == 0:  # ~once per second at 10 Hz
                print(f"pose=({x:.2f},{y:.2f},{theta:+.2f}) "
                      f"dist={dist:.2f} vx={vx:.2f} omega={omega:+.2f} "
                      f"pose_age={pose.pose_age_s():.2f}s")
            step += 1

            rclpy.spin_once(node, timeout_sec=0.0)  # process any pending ROS2 callbacks
            time.sleep(CONTROL_DT)

    except KeyboardInterrupt:
        print("\nAborted by user.")
    finally:
        # Always try to send a stop command, even on error/abort.
        try:
            node.send(0.0, 0.0, 0.0)
        except Exception:
            pass
        pose.close()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()