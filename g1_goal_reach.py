"""
g1_goal_reach.py

Autonomous goal-reaching control loop for the Unitree G1, using an external
Lighthouse pose feed (via Crazyflie, fused with the G1's own IMU yaw), with
NO CBF / obstacle avoidance yet.

Usage:
    python3 g1_goal_reach.py <network_interface> <goal_x> <goal_y>
"""

import math
import sys
import time

from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_
from unitree_sdk2py.g1.loco.g1_loco_client import LocoClient

from pose_source import PoseSource


CONTROL_RATE_HZ = 20
GOAL_TOLERANCE_M = 0.15
MAX_LINEAR_SPEED = 0.3
MAX_YAW_SPEED = 0.3
KP_LINEAR = 0.6
KP_YAW = 1.0


class G1State:
    def __init__(self):
        self.imu_yaw = None

    def low_state_callback(self, msg: LowState_):
        self.imu_yaw = msg.imu_state.rpy[2]


def clamp(value, limit):
    return max(-limit, min(limit, value))


def compute_velocity_command(x, y, yaw, goal_x, goal_y):
    dx = goal_x - x
    dy = goal_y - y
    distance = math.hypot(dx, dy)

    if distance < GOAL_TOLERANCE_M:
        return 0.0, 0.0, 0.0, distance

    desired_heading = math.atan2(dy, dx)
    heading_error = _wrap_angle(desired_heading - yaw)

    world_vx = KP_LINEAR * dx
    world_vy = KP_LINEAR * dy
    body_vx = math.cos(-yaw) * world_vx - math.sin(-yaw) * world_vy
    body_vy = math.sin(-yaw) * world_vx + math.cos(-yaw) * world_vy

    vx = clamp(body_vx, MAX_LINEAR_SPEED)
    vy = clamp(body_vy, MAX_LINEAR_SPEED)
    vyaw = clamp(KP_YAW * heading_error, MAX_YAW_SPEED)

    return vx, vy, vyaw, distance


def _wrap_angle(angle_rad):
    return (angle_rad + math.pi) % (2 * math.pi) - math.pi


def main():
    if len(sys.argv) != 4:
        print(f"Usage: python3 {sys.argv[0]} <network_interface> <goal_x> <goal_y>")
        sys.exit(1)

    network_interface = sys.argv[1]
    goal_x = float(sys.argv[2])
    goal_y = float(sys.argv[3])

    print("WARNING: this sends live velocity commands with no obstacle avoidance.")
    print("Make sure the area around the robot is clear.")
    input("Press Enter to continue...")

    ChannelFactoryInitialize(0, network_interface)

    g1_state = G1State()
    lowstate_subscriber = ChannelSubscriber("rt/lowstate", LowState_)
    lowstate_subscriber.Init(g1_state.low_state_callback, 10)

    loco_client = LocoClient()
    loco_client.SetTimeout(10.0)
    loco_client.Init()

    print("Waiting for IMU data from the robot...")
    while g1_state.imu_yaw is None:
        time.sleep(0.1)
    print("Got IMU data.")

    known_room_frame_heading_rad = 0.0
    pose_source = PoseSource()
    print("Connecting to Crazyflie over radio...")
    pose_source.connect()
    print("Connected. Waiting for a stable Lighthouse position fix...")
    pose_source.calibrate(known_room_frame_heading_rad, g1_state.imu_yaw)

    period = 1.0 / CONTROL_RATE_HZ
    print(f"Starting control loop toward goal ({goal_x}, {goal_y})...")
    try:
        while True:
            loop_start = time.time()

            x, y, yaw = pose_source.get_pose(g1_state.imu_yaw)
            vx, vy, vyaw, distance = compute_velocity_command(x, y, yaw, goal_x, goal_y)

            if distance < GOAL_TOLERANCE_M:
                print(f"Goal reached (distance={distance:.2f} m). Stopping.")
                loco_client.Move(0.0, 0.0, 0.0)
                break

            loco_client.Move(vx, vy, vyaw)
            print(f"pose=({x:.2f},{y:.2f},{math.degrees(yaw):.1f} deg) "
                  f"dist={distance:.2f}m cmd=(vx={vx:.2f}, vy={vy:.2f}, vyaw={vyaw:.2f})")

            elapsed = time.time() - loop_start
            time.sleep(max(0.0, period - elapsed))
    except KeyboardInterrupt:
        print("Interrupted. Commanding stop.")
        loco_client.Move(0.0, 0.0, 0.0)
    finally:
        pose_source.close()


if __name__ == "__main__":
    main()
