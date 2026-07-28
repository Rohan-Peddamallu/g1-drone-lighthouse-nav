#!/usr/bin/env python3
"""Radio-only check: can both Crazyflies stream pose at once?

Run this BEFORE g1_desktop_controller.py. It opens the same two links the
controller opens, at the same log rates, and reports sustained update rate and
staleness for each -- with no robot involved and nothing published to /cmd_vel.

Both drones sharing a single Crazyradio is the known weak point: the dongle
time-slices between links, so combined log bandwidth is what triggers
"Too many packets lost". If this test can't hold both links, the controller
won't either -- the fix is a second dongle (set OBSTACLE_CRAZYFLIE_URI to
radio://1/...) or a longer log period.

    python3 test_dual_link.py           # 20 s
    python3 test_dual_link.py 60        # 60 s
"""
import sys
import time

from pose_source import (CRAZYFLIE_URI, OBSTACLE_CRAZYFLIE_URI,
                         CrazyflieLighthousePose)

ROBOT_LOG_PERIOD_MS = 20       # keep in sync with g1_desktop_controller.py
OBSTACLE_LOG_PERIOD_MS = 100   # keep in sync with g1_desktop_controller.py
STALE_S = 0.5                 # OBSTACLE_POSE_MAX_AGE_S in the controller


def main():
    duration = float(sys.argv[1]) if len(sys.argv) > 1 else 20.0

    robot = CrazyflieLighthousePose(CRAZYFLIE_URI,
                                    log_period_ms=ROBOT_LOG_PERIOD_MS)
    obstacle = CrazyflieLighthousePose(OBSTACLE_CRAZYFLIE_URI,
                                       log_period_ms=OBSTACLE_LOG_PERIOD_MS)

    print(f"robot    : {CRAZYFLIE_URI}  @ "
          f"{1000 / ROBOT_LOG_PERIOD_MS:.0f} Hz")
    print(f"obstacle : {OBSTACLE_CRAZYFLIE_URI}  @ "
          f"{1000 / OBSTACLE_LOG_PERIOD_MS:.0f} Hz")
    if CRAZYFLIE_URI.split('/')[2] == OBSTACLE_CRAZYFLIE_URI.split('/')[2]:
        print("NOTE: both URIs use the same dongle index -- one radio is "
              "carrying both links.\n")

    print("Connecting robot drone ...")
    robot.connect()
    print("Connecting obstacle drone ...")
    obstacle.connect()
    print(f"\nBoth links up. Sampling for {duration:.0f} s "
          f"(Ctrl-C to stop early).\n")

    stats = {"robot": {"stale": 0, "n": 0}, "obstacle": {"stale": 0, "n": 0}}
    t0 = time.time()
    last_print = 0.0
    try:
        while time.time() - t0 < duration:
            for name, src in (("robot", robot), ("obstacle", obstacle)):
                age = src.pose_age_s()
                stats[name]["n"] += 1
                if age > STALE_S:
                    stats[name]["stale"] += 1

            now = time.time() - t0
            if now - last_print >= 0.5:
                last_print = now
                rx, ry = robot.get_xy()
                ox, oy = obstacle.get_xy()
                sep = ((rx - ox) ** 2 + (ry - oy) ** 2) ** 0.5
                print(f"t={now:5.1f}s  robot({rx:+.2f},{ry:+.2f}) "
                      f"age {robot.pose_age_s() * 1e3:4.0f}ms | "
                      f"obstacle({ox:+.2f},{oy:+.2f}) "
                      f"age {obstacle.pose_age_s() * 1e3:4.0f}ms | "
                      f"separation {sep:.2f} m")
            time.sleep(0.01)
    except KeyboardInterrupt:
        print("\ninterrupted")
    finally:
        print("\n--- link quality ---")
        ok = True
        for name in ("robot", "obstacle"):
            s = stats[name]
            pct = 100.0 * s["stale"] / max(s["n"], 1)
            verdict = "OK" if pct < 1.0 else "DEGRADED"
            ok &= pct < 1.0
            print(f"{name:9s}: {pct:5.2f}% of samples older than "
                  f"{STALE_S:.1f}s  -> {verdict}")
        print("\nBoth links healthy -- safe to run the controller."
              if ok else
              "\nAt least one link is dropping. The controller will keep "
              "stopping on stale pose.\nFix: add a second Crazyradio and set "
              "OBSTACLE_CRAZYFLIE_URI to radio://1/..., or raise "
              "OBSTACLE_LOG_PERIOD_MS.")
        robot.close()
        obstacle.close()


if __name__ == "__main__":
    main()
