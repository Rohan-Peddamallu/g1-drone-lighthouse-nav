"""
check_g1_fsm.py

Stage 3 hardware check: queries the G1's current FSM/loco state via LocoClient
getters only. Read-only -- calls only the GET_FSM_ID / GET_FSM_MODE /
GET_BALANCE_MODE RPCs (API ids 7001/7002/7003). No SetFsmId, Start, Damp,
Move, or SetVelocity is ever called, so this cannot move or re-power the
robot.

NOTE: the installed unitree_sdk2py (1.0.1) only wraps GetFsmId() as a public
method; GetFsmMode/GetBalanceMode are registered RPCs without a convenience
wrapper in this version, so we call the same low-level _Call() the wrapper
itself uses, for the already-registered GET api ids only.

Usage:
    python3 check_g1_fsm.py <network_interface>
"""
import json
import sys

from unitree_sdk2py.core.channel import ChannelFactoryInitialize
from unitree_sdk2py.g1.loco.g1_loco_client import LocoClient
from unitree_sdk2py.g1.loco.g1_loco_api import (
    ROBOT_API_ID_LOCO_GET_FSM_MODE,
    ROBOT_API_ID_LOCO_GET_BALANCE_MODE,
)


def get_int(loco_client, api_id):
    code, data = loco_client._Call(api_id, json.dumps({}))
    if code != 0:
        return code, None
    return code, json.loads(data).get("data")

FSM_NAMES = {
    0: "ZERO_TORQUE",
    1: "DAMP",
    2: "SQUAT",
    3: "SIT",
    4: "STAND_UP",
    500: "START (walking-capable)",
    702: "LIE_TO_STAND_UP",
    706: "SQUAT_TO_STAND_UP / STAND_UP_TO_SQUAT",
}


def main():
    if len(sys.argv) != 2:
        print(f"Usage: python3 {sys.argv[0]} <network_interface>")
        sys.exit(1)

    network_interface = sys.argv[1]

    print(f"Initializing DDS on interface '{network_interface}' (domain 0)...")
    ChannelFactoryInitialize(0, network_interface)

    loco_client = LocoClient()
    loco_client.SetTimeout(10.0)
    loco_client.Init()

    print("Querying current state (read-only -- no Set*/Start/Damp/Move/SetVelocity calls)...\n")

    fsm_code, fsm_id = loco_client.GetFsmId()
    name = FSM_NAMES.get(fsm_id, "unknown")
    print(f"  GetFsmId()      -> code={fsm_code}  fsm_id={fsm_id}  ({name})")

    mode_code, fsm_mode = get_int(loco_client, ROBOT_API_ID_LOCO_GET_FSM_MODE)
    print(f"  GetFsmMode()    -> code={mode_code}  fsm_mode={fsm_mode}")

    bal_code, balance_mode = get_int(loco_client, ROBOT_API_ID_LOCO_GET_BALANCE_MODE)
    print(f"  GetBalanceMode()-> code={bal_code}  balance_mode={balance_mode}")

    print("\nDone. No commands were sent to the robot.")


if __name__ == "__main__":
    main()
