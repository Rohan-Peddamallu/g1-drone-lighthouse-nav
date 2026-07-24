"""
check_crazyflie_yaw.py

Standalone sanity check: connects to the Crazyflie and prints ONLY its raw
onboard yaw estimate (stateEstimate.yaw), straight from the firmware, with
no calibration/offset/fusion applied. Use this to confirm the drone's
reported heading actually matches its physical orientation before trusting
anything downstream in pose_source.py.

Per the convention noted in pose_source.py: -180 = turned right,
-90 = facing forward, 0 = facing left, 90 = facing backwards.

Usage:
    python3 check_crazyflie_yaw.py
"""

import math
import time

import cflib.crtp
from cflib.crazyflie import Crazyflie
from cflib.crazyflie.log import LogConfig
from cflib.crazyflie.syncCrazyflie import SyncCrazyflie
from cflib.crazyflie.syncLogger import SyncLogger

CRAZYFLIE_URI = 'radio://0/80/2M/E7E7E7E713'
DURATION_S = 20.0


def main():
    cflib.crtp.init_drivers()
    print(f"Connecting to {CRAZYFLIE_URI} ...")

    with SyncCrazyflie(CRAZYFLIE_URI, cf=Crazyflie(rw_cache='./cache')) as scf:
        print("Connected.")

        logconf = LogConfig(name='YawCheck', period_in_ms=100)
        logconf.add_variable('stateEstimate.yaw', 'float')

        scf.cf.log.add_config(logconf)

        print(f"Streaming raw yaw for {DURATION_S:.0f}s (Ctrl+C to stop early)...\n")
        deadline = time.time() + DURATION_S
        with SyncLogger(scf, logconf) as logger:
            for timestamp, data, _ in logger:
                yaw_deg = data['stateEstimate.yaw']
                yaw_rad = math.radians(yaw_deg)
                print(f"yaw: {yaw_deg:+7.1f} deg  ({yaw_rad:+.3f} rad)")
                if time.time() >= deadline:
                    break
        print("\nDone.")


if __name__ == "__main__":
    main()
