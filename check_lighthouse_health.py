"""
check_lighthouse_health.py

Diagnoses WHY the Crazyflie's position estimate is diverging.

The autopilot log showed position drifting ~27 m while the robot was stationary,
then snapping back to exactly (0, 0) several times. That pattern means the onboard
Kalman filter is dead-reckoning on IMU alone (accelerometer bias integrates
quadratically) and only occasionally receiving a Lighthouse fix that yanks it back
to truth. This script confirms that by showing, in real time:

  * which base stations the deck can actually SEE      (lighthouse.bsActive)
  * which base stations have valid geometry/calibration (lighthouse.bsAvailable)
  * how confident the estimator is in its position     (kalman.varPX / varPY)
  * the resulting position, in meters                  (stateEstimate.x / y / z)

Healthy: bsActive shows >=2 base stations continuously, varPX/varPY stay small
(< ~0.01) and steady, and x/y sit still when the drone sits still.

Broken:  bsActive is 0 or flickering, and/or varPX/varPY climb without bound --
that is exactly the divergence seen in the autopilot run.

Usage:
    python3 check_lighthouse_health.py
"""

import time

import cflib.crtp
from cflib.crazyflie import Crazyflie
from cflib.crazyflie.log import LogConfig
from cflib.crazyflie.syncCrazyflie import SyncCrazyflie

CRAZYFLIE_URI = 'radio://0/80/2M/E7E7E7E713'
DURATION_S = 25.0

latest = {}


def _bits(mask):
    """Render a base-station bitmask as a readable list, e.g. 3 -> 'BS0,BS1'."""
    if mask is None:
        return "n/a"
    if mask == 0:
        return "NONE"
    return ",".join(f"BS{i}" for i in range(16) if mask & (1 << i))


def _popcount(mask):
    return bin(mask).count("1") if mask else 0


def _on_data(timestamp, data, logconf):
    latest.update(data)


def _add_if_present(logconf, toc, group, name, fetch_as):
    """Only log variables this firmware actually exposes, so we never hard-crash."""
    if group in toc and name in toc[group]:
        logconf.add_variable(f'{group}.{name}', fetch_as)
        return True
    print(f"  [warn] {group}.{name} not in this firmware's log TOC -- skipping")
    return False


def main():
    cflib.crtp.init_drivers()
    print(f"Connecting to {CRAZYFLIE_URI} ...")

    with SyncCrazyflie(CRAZYFLIE_URI, cf=Crazyflie(rw_cache='./cache')) as scf:
        print("Connected.\n")
        toc = scf.cf.log.toc.toc

        print("Checking log TOC for the variables we need:")
        lh_conf = LogConfig(name='LH', period_in_ms=100)
        has_active = _add_if_present(lh_conf, toc, 'lighthouse', 'bsActive', 'uint16_t')
        has_avail = _add_if_present(lh_conf, toc, 'lighthouse', 'bsAvailable', 'uint16_t')
        _add_if_present(lh_conf, toc, 'kalman', 'varPX', 'float')
        _add_if_present(lh_conf, toc, 'kalman', 'varPY', 'float')

        if not has_active and not has_avail:
            print("\n!! No lighthouse.* log variables at all. Either the Lighthouse deck")
            print("   is not attached/detected, or this firmware was built without it.")
            print("   Check `cfclient` -> Console tab on boot for deck detection.\n")

        pos_conf = LogConfig(name='Pos', period_in_ms=100)
        _add_if_present(pos_conf, toc, 'stateEstimate', 'x', 'float')
        _add_if_present(pos_conf, toc, 'stateEstimate', 'y', 'float')
        _add_if_present(pos_conf, toc, 'stateEstimate', 'z', 'float')
        _add_if_present(pos_conf, toc, 'stateEstimate', 'yaw', 'float')

        for conf in (lh_conf, pos_conf):
            if conf.variables:
                scf.cf.log.add_config(conf)
                conf.data_received_cb.add_callback(_on_data)
                conf.start()

        print(f"\nStreaming for {DURATION_S:.0f}s. KEEP THE DRONE COMPLETELY STILL.")
        print("If x/y wander while it is stationary, the estimator is diverging.\n")

        t0 = time.time()
        x0 = y0 = None
        max_drift = 0.0
        active_seen = []

        try:
            while time.time() - t0 < DURATION_S:
                time.sleep(0.25)
                if not latest:
                    continue

                x = latest.get('stateEstimate.x')
                y = latest.get('stateEstimate.y')
                z = latest.get('stateEstimate.z')
                yaw = latest.get('stateEstimate.yaw')
                act = latest.get('lighthouse.bsActive')
                avail = latest.get('lighthouse.bsAvailable')
                vpx = latest.get('kalman.varPX')
                vpy = latest.get('kalman.varPY')

                if x is not None and x0 is None:
                    x0, y0 = x, y
                if x is not None and x0 is not None:
                    drift = ((x - x0) ** 2 + (y - y0) ** 2) ** 0.5
                    max_drift = max(max_drift, drift)
                else:
                    drift = 0.0

                if act is not None:
                    active_seen.append(_popcount(act))

                print(
                    f"t={time.time()-t0:5.1f}s | "
                    f"pos=({x if x is None else round(x,3):>7}, {y if y is None else round(y,3):>7}, "
                    f"{z if z is None else round(z,3):>6}) "
                    f"yaw={yaw if yaw is None else round(yaw,1):>7} | "
                    f"drift={drift:5.2f}m | "
                    f"bsActive={_bits(act):<12} bsAvail={_bits(avail):<12} | "
                    f"varPX={vpx if vpx is None else format(vpx,'.4f')} "
                    f"varPY={vpy if vpy is None else format(vpy,'.4f')}"
                )
        except KeyboardInterrupt:
            print("\nInterrupted.")

        for conf in (lh_conf, pos_conf):
            if conf.variables:
                conf.stop()

        # ---- verdict ----
        print("\n=========== VERDICT ===========")
        print(f"Max position drift while stationary: {max_drift:.2f} m")
        if active_seen:
            avg_bs = sum(active_seen) / len(active_seen)
            zero_frac = active_seen.count(0) / len(active_seen)
            print(f"Base stations visible: avg {avg_bs:.2f}, "
                  f"{zero_frac*100:.0f}% of samples saw ZERO")
            if avg_bs < 2:
                print(">>> ROOT CAUSE: fewer than 2 base stations visible on average.")
                print("    The Lighthouse deck cannot constrain position, so the EKF")
                print("    dead-reckons on IMU and diverges. Fix base-station placement,")
                print("    line of sight, and geometry calibration before using this pose.")
        else:
            print("No lighthouse.bsActive data was received at all.")

        if max_drift > 0.5:
            print(">>> Position moved >0.5 m while the drone was stationary.")
            print("    This pose feed is NOT trustworthy for closed-loop control.")
        elif max_drift < 0.1 and active_seen and sum(active_seen)/len(active_seen) >= 2:
            print(">>> Pose looks stable and well-constrained.")
        print("===============================")


if __name__ == "__main__":
    main()
