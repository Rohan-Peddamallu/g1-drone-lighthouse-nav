"""
g1_goal_reach.py

Autonomous goal-reaching control loop for the Unitree G1, using an external
Lighthouse pose feed (via Crazyflie, fused with the G1's own IMU yaw), with
NO CBF / obstacle avoidance yet.

Usage:
    python3 g1_goal_reach.py <network_interface> <goal_x> <goal_y>
"""

"enx00e04c682128 is network interface"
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

# FSM ids per unitree_sdk2py's g1_loco_client.py wrapper methods (ZeroTorque/Damp/
# Squat2StandUp). Move()/SetVelocity() are silently ignored by the robot while it's in
# zero-torque or damp, so we must confirm/transition out of those before entering the
# control loop. NOTE: this used to call Start() (FSM 500) to arm -- that isn't the
# documented path. Unitree's own g1_loco_client_example.py always stands up via
# Damp() -> Squat2StandUp() (legs already under the robot) or Damp() -> Lie2StandUp()
# (lying flat, face up, hard flat ground) and calls Move()/SetVelocity() directly after
# that, with no Start() anywhere -- so we follow that sequence instead.
FSM_ID_ZERO_TORQUE = 0
FSM_ID_DAMP = 1
FSM_ID_SQUAT_TO_STANDUP = 706
FSM_ARM_TIMEOUT_S = 8.0  # stand-up is a physical motion, not a flag flip -- give it headroom
FSM_POLL_INTERVAL_S = 0.2

# Crazyflie logs position at period_in_ms=10 (100 Hz); if we haven't seen a fresh sample in
# this long, the radio link or Lighthouse fix has dropped -- stop rather than act on stale (x, y).
POSE_STALE_TIMEOUT_S = 0.5
MAX_CONSECUTIVE_PUBLISH_FAILURES = 5


class G1State:
    def __init__(self):
        self.imu_yaw = None

    def low_state_callback(self, msg: LowState_):
        self.imu_yaw = msg.imu_state.rpy[2]


def clamp(value, limit):
    return max(-limit, min(limit, value))


def clamp_vector(vx, vy, limit):
    speed = math.hypot(vx, vy)
    if speed > limit:
        scale = limit / speed
        return vx * scale, vy * scale
    return vx, vy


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

    vx, vy = clamp_vector(body_vx, body_vy, MAX_LINEAR_SPEED)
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

    fsm_get_code, fsm_id = loco_client.GetFsmId()
    print(f"[DEBUG] initial fsm_id={fsm_id} (get_code={fsm_get_code})")
    if fsm_id in (FSM_ID_ZERO_TORQUE, FSM_ID_DAMP):
        print(f"Robot is in FSM {fsm_id} (zero-torque/damp) -- velocity commands are "
              f"ignored by the robot in this state. Sending Damp() then Squat2StandUp() "
              f"to bring it to a walking-capable stance (legs assumed already under the "
              f"robot, not lying flat)...")
        loco_client.Damp()
        time.sleep(0.5)
        loco_client.Squat2StandUp()
        deadline = time.time() + FSM_ARM_TIMEOUT_S
        while time.time() < deadline:
            time.sleep(FSM_POLL_INTERVAL_S)
            fsm_get_code, fsm_id = loco_client.GetFsmId()
            if fsm_id not in (FSM_ID_ZERO_TORQUE, FSM_ID_DAMP):
                break
        print(f"[DEBUG] fsm_id after Squat2StandUp() attempt={fsm_id} (get_code={fsm_get_code})")
        if fsm_id in (FSM_ID_ZERO_TORQUE, FSM_ID_DAMP):
            print("WARNING: robot is still in zero-torque/damp after Squat2StandUp(). If "
                  "it's actually lying flat (face up, hard flat ground) use Lie2StandUp() "
                  "instead -- this script won't guess that for you. Continuing, but Move() "
                  "calls will probably keep being ignored until the FSM changes.")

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
    consecutive_publish_failures = 0
    print(f"Starting control loop toward goal ({goal_x}, {goal_y})...")
    try:
        while True:
            loop_start = time.time()

            pose_age = pose_source.pose_age_s()
            if pose_age > POSE_STALE_TIMEOUT_S:
                print(f"[SAFETY] Lighthouse pose is stale ({pose_age:.2f}s old) -- "
                      f"stopping instead of acting on outdated position.")
                loco_client.SetVelocity(0.0, 0.0, 0.0, 1.0)
                elapsed = time.time() - loop_start
                time.sleep(max(0.0, period - elapsed))
                continue

            x, y, yaw = pose_source.get_pose(g1_state.imu_yaw)
            vx, vy, vyaw, distance = compute_velocity_command(x, y, yaw, goal_x, goal_y)

            if distance < GOAL_TOLERANCE_M:
                print(f"Goal reached (distance={distance:.2f} m). Stopping.")
                loco_client.Move(0.0, 0.0, 0.0)
                break

            fsm_get_code, fsm_id = loco_client.GetFsmId()
            print(f"[DEBUG] target_pose=(x={x:.3f}, y={y:.3f}, yaw={math.degrees(yaw):.1f}deg) "
                  f"goal=({goal_x:.3f}, {goal_y:.3f}) cmd_vel=(vx={vx:.3f}, vy={vy:.3f}, vyaw={vyaw:.3f}) "
                  f"fsm_id={fsm_id} (get_code={fsm_get_code})")

            publish_code = loco_client.SetVelocity(vx, vy, vyaw, 1.0)
            print(f"[DEBUG] publish_success={publish_code == 0} (code={publish_code})")

            if publish_code != 0:
                consecutive_publish_failures += 1
                if consecutive_publish_failures >= MAX_CONSECUTIVE_PUBLISH_FAILURES:
                    print(f"[SAFETY] {consecutive_publish_failures} consecutive failed "
                          f"velocity publishes -- aborting and requesting damp.")
                    loco_client.Damp()
                    break
            else:
                consecutive_publish_failures = 0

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
