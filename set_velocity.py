"""
set_velocity.py

Minimal hardware test: sends a single SetVelocity() command to the G1 for a
fixed duration, then stops. Assumes the robot is ALREADY standing in a
walking-capable FSM state (not zero-torque/damp) -- this script does not
send Damp()/Squat2StandUp(), it only checks and warns.

Usage:
    python3 set_velocity.py <network_interface> <vx> <vy> <vyaw> <duration_s>
"""
import sys
import time

from unitree_sdk2py.core.channel import ChannelFactoryInitialize
from unitree_sdk2py.g1.loco.g1_loco_client import LocoClient

FSM_ID_ZERO_TORQUE = 0
FSM_ID_DAMP = 1
CONTROL_RATE_HZ = 20


def main():
    if len(sys.argv) != 6:
        print(f"Usage: python3 {sys.argv[0]} <network_interface> <vx> <vy> <vyaw> <duration_s>")
        sys.exit(1)

    network_interface = sys.argv[1]
    vx = float(sys.argv[2])
    vy = float(sys.argv[3])
    vyaw = float(sys.argv[4])
    duration_s = float(sys.argv[5])

    print(f"WARNING: this sends a live velocity command vx={vx} vy={vy} vyaw={vyaw} "
          f"for {duration_s}s. Make sure the area around the robot is clear.")
    input("Press Enter to continue...")

    ChannelFactoryInitialize(0, network_interface)

    loco_client = LocoClient()
    loco_client.SetTimeout(10.0)
    loco_client.Init()

    fsm_get_code, fsm_id = loco_client.GetFsmId()
    print(f"[DEBUG] initial fsm_id={fsm_id} (get_code={fsm_get_code})")
    if fsm_id in (FSM_ID_ZERO_TORQUE, FSM_ID_DAMP):
        print("WARNING: robot is in zero-torque/damp -- SetVelocity() will likely be "
              "ignored. This script will not stand it up for you (see test_arm_sequence.py). "
              "Sending the command anyway.")

    period = 1.0 / CONTROL_RATE_HZ
    deadline = time.time() + duration_s
    try:
        while time.time() < deadline:
            loop_start = time.time()
            publish_code = loco_client.SetVelocity(vx, vy, vyaw, 1.0)
            print(f"[DEBUG] SetVelocity(vx={vx}, vy={vy}, vyaw={vyaw}) "
                  f"publish_success={publish_code == 0} (code={publish_code})")
            elapsed = time.time() - loop_start
            time.sleep(max(0.0, period - elapsed))
    finally:
        print("Duration elapsed. Commanding stop.")
        loco_client.Move(0.0, 0.0, 0.0)


if __name__ == "__main__":
    main()
