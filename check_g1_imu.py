"""
check_g1_imu.py

Stage 2 hardware check: subscribes to the G1's rt/lowstate topic and prints
IMU yaw. Read-only -- no LocoClient, no FSM changes, no motion commands of
any kind are sent to the robot.

Usage:
    python3 check_g1_imu.py <network_interface> [num_samples]
"""
import sys
import time

from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_


def main():
    if len(sys.argv) < 2:
        print(f"Usage: python3 {sys.argv[0]} <network_interface> [num_samples]")
        sys.exit(1)

    network_interface = sys.argv[1]
    num_samples = int(sys.argv[2]) if len(sys.argv) > 2 else 10

    latest = {"msg": None, "count": 0}

    def callback(msg: LowState_):
        latest["msg"] = msg
        latest["count"] += 1

    print(f"Initializing DDS on interface '{network_interface}' (domain 0)...")
    ChannelFactoryInitialize(0, network_interface)

    sub = ChannelSubscriber("rt/lowstate", LowState_)
    sub.Init(callback, 10)

    print(f"Subscribed to rt/lowstate. Waiting for {num_samples} samples "
          f"(Ctrl+C to stop early)...\n")

    try:
        seen = 0
        last_printed = 0
        deadline = time.time() + 15.0
        while seen < num_samples and time.time() < deadline:
            if latest["count"] > last_printed:
                last_printed = latest["count"]
                seen += 1
                msg = latest["msg"]
                roll, pitch, yaw = msg.imu_state.rpy
                print(f"  sample {seen:3d}: rpy=(roll={roll:+.4f}, pitch={pitch:+.4f}, "
                      f"yaw={yaw:+.4f}) rad")
            time.sleep(0.05)

        if seen == 0:
            print("\n[WARN] No rt/lowstate messages received within 15s. Check that:\n"
                  "  - the network interface name is correct\n"
                  "  - the robot is powered on and connected via that interface\n"
                  "  - nothing else on this machine is holding the DDS domain")
        else:
            print(f"\nReceived {seen} sample(s). No commands were sent to the robot.")
    except KeyboardInterrupt:
        print("\nInterrupted.")


if __name__ == "__main__":
    main()
