"""
test_arm_sequence.py

Stage 4 hardware test: sends ONLY the stand-up arm sequence
(Damp() -> Squat2StandUp()) and polls GetFsmId() until it settles or times
out. Does NOT call Move()/SetVelocity() -- no locomotion commands are sent.

Usage:
    python3 test_arm_sequence.py <network_interface>
"""
import sys
import time

from unitree_sdk2py.core.channel import ChannelFactoryInitialize
from unitree_sdk2py.g1.loco.g1_loco_client import LocoClient

FSM_ID_ZERO_TORQUE = 0
FSM_ID_DAMP = 1
FSM_ARM_TIMEOUT_S = 8.0
FSM_POLL_INTERVAL_S = 0.2

FSM_NAMES = {
    0: "ZERO_TORQUE",
    1: "DAMP",
    2: "SQUAT",
    3: "SIT",
    4: "STAND_UP",
    500: "START",
    702: "LIE_TO_STAND_UP",
    706: "SQUAT_TO_STAND_UP / STAND_UP_TO_SQUAT",
}


def describe(fsm_id):
    return FSM_NAMES.get(fsm_id, "unknown")


def main():
    if len(sys.argv) != 2:
        print(f"Usage: python3 {sys.argv[0]} <network_interface>")
        sys.exit(1)

    network_interface = sys.argv[1]

    print("This will send Damp() then Squat2StandUp() to the real robot.")
    print("No Move()/SetVelocity() calls will be sent -- this script only arms/stands it up.")
    input("Press Enter to continue, Ctrl+C to abort...")

    ChannelFactoryInitialize(0, network_interface)

    loco_client = LocoClient()
    loco_client.SetTimeout(10.0)
    loco_client.Init()

    fsm_get_code, fsm_id = loco_client.GetFsmId()
    print(f"\n[DEBUG] initial fsm_id={fsm_id} ({describe(fsm_id)}) (get_code={fsm_get_code})")

    if fsm_id not in (FSM_ID_ZERO_TORQUE, FSM_ID_DAMP):
        print(f"Robot is already out of zero-torque/damp (fsm_id={fsm_id}, "
              f"{describe(fsm_id)}). Nothing to do -- exiting without sending any commands.")
        return

    print("Sending Damp()...")
    damp_code = loco_client.Damp()
    print(f"[DEBUG] Damp() code={damp_code}")
    time.sleep(0.5)

    print("Sending Squat2StandUp()...")
    stand_code = loco_client.Squat2StandUp()
    print(f"[DEBUG] Squat2StandUp() code={stand_code}")

    print(f"Polling GetFsmId() for up to {FSM_ARM_TIMEOUT_S}s...")
    deadline = time.time() + FSM_ARM_TIMEOUT_S
    while time.time() < deadline:
        time.sleep(FSM_POLL_INTERVAL_S)
        fsm_get_code, fsm_id = loco_client.GetFsmId()
        print(f"  fsm_id={fsm_id} ({describe(fsm_id)}) (get_code={fsm_get_code})")
        if fsm_id not in (FSM_ID_ZERO_TORQUE, FSM_ID_DAMP):
            break

    print(f"\nFinal fsm_id={fsm_id} ({describe(fsm_id)})")
    if fsm_id in (FSM_ID_ZERO_TORQUE, FSM_ID_DAMP):
        print("Still in zero-torque/damp after Squat2StandUp(). If the robot is actually "
              "lying flat (face up, hard flat ground), that call doesn't apply -- "
              "Lie2StandUp() would be the one to try instead, but this script won't send "
              "that automatically.")
    else:
        print("Left zero-torque/damp. No velocity commands were sent by this script.")


if __name__ == "__main__":
    main()
