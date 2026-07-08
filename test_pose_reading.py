"""
test_pose_reading.py

Isolated test of the Crazyflie/Lighthouse pose feed -- no G1 involved.

Connects via PoseSource, then prints (x, y) in a loop so you can move the
drone by hand and confirm the Lighthouse position estimate tracks it.

Usage:
    python3 test_pose_reading.py
"""

import time

from pose_source import PoseSource


def main():
    pose_source = PoseSource()
    print("Connecting to Crazyflie over radio...")
    pose_source.connect()
    print("Connected. Move the drone around and watch the (x, y) values below.")
    print("Press Ctrl+C to stop.\n")

    try:
        while True:
            x, y = pose_source.read_lighthouse_xy()
            print(f"x={x:+.3f} m  y={y:+.3f} m")
            time.sleep(0.2)
    except KeyboardInterrupt:
        print("\nStopping.")
    finally:
        pose_source.close()


if __name__ == "__main__":
    main()
