"""
pose_source.py

Reads the Crazyflie drone's (x, y) position -- estimated onboard by its own
Kalman filter from the Lighthouse deck -- over radio via cflib, and turns it
into a fused (x, y, yaw) pose by combining it with the G1's own IMU yaw.

REQUIREMENTS
------------
    pip install cflib

Connect a Crazyradio (or Crazyradio 2.0) dongle to the machine running this
script, and set CRAZYFLIE_URI below to match your drone's radio address
(check with the `cfclient` GUI tool if unsure, or `cflib.crtp.scan_interfaces()`).
"""

import math
import time
from threading import Event

import cflib.crtp
from cflib.crazyflie import Crazyflie
from cflib.crazyflie.log import LogConfig
from cflib.crazyflie.syncCrazyflie import SyncCrazyflie

# Set this to your Crazyflie's actual radio URI.
# 'radio://0/80/2M/E7E7E7E710' matches the URI used in the lab's existing
# fly_LQR.py / debug_axis.py scripts -- confirm it's still correct for your
# specific drone before relying on it.
CRAZYFLIE_URI = 'radio://0/80/2M/E7E7E7E710'


class CrazyflieLighthousePose:
    """
    Connects to a Crazyflie over radio and continuously caches its latest
    onboard position estimate, which the Crazyflie's own EKF computes by
    fusing Lighthouse base-station angles with its IMU.

    NOTE ON VARIABLE NAMES: this reads 'stateEstimateZ.x/y/z' (not the plain
    'stateEstimate.x/y'). This matches the lab's existing flight code
    (JY-HIM4U/crazyflie-lib-python, fly_LQR.py / debug_axis.py) -- that repo's
    connect() sets stabilizer.estimator=2 (Kalman) before logging, which is
    what populates this particular variable group.

    Usage:
        cf_pose = CrazyflieLighthousePose(CRAZYFLIE_URI)
        cf_pose.connect()
        ...
        x, y = cf_pose.get_xy()   # non-blocking, returns latest cached value
        ...
        cf_pose.close()
    """

    def __init__(self, uri):
        self.uri = uri
        self._x = None
        self._y = None
        self._z = None
        self._scf = None
        self._logconf = None
        self._ready = Event()

    def connect(self, timeout=10.0):
        cflib.crtp.init_drivers()
        self._scf = SyncCrazyflie(self.uri, cf=Crazyflie(rw_cache='./cache'))
        self._scf.open_link()

        self._scf.cf.param.set_value("stabilizer.estimator", 2)  # Kalman

        self._logconf = LogConfig(name='Position', period_in_ms=10)
        self._logconf.add_variable('stateEstimateZ.x', 'float')
        self._logconf.add_variable('stateEstimateZ.y', 'float')
        self._logconf.add_variable('stateEstimateZ.z', 'float')
        self._scf.cf.log.add_config(self._logconf)
        self._logconf.data_received_cb.add_callback(self._log_callback)
        self._logconf.start()

        if not self._ready.wait(timeout=timeout):
            raise RuntimeError(
                "Timed out waiting for the Crazyflie's first position sample. "
                "Check the radio link and that the Lighthouse deck has a valid pose."
            )

    def _log_callback(self, timestamp, data, logconf):
        self._x = data['stateEstimateZ.x'] * 1e-3
        self._y = data['stateEstimateZ.y'] * 1e-3
        self._z = data['stateEstimateZ.z'] * 1e-3
        self._ready.set()

    def get_xy(self):
        if self._x is None or self._y is None:
            raise RuntimeError("No position data received yet. Did you call connect()?")
        return self._x, self._y

    def close(self):
        if self._logconf is not None:
            self._logconf.stop()
        if self._scf is not None:
            self._scf.close_link()


class PoseSource:
    def __init__(self, crazyflie_uri=CRAZYFLIE_URI):
        self.yaw_offset = 0.0
        self._calibrated = False
        self._cf_pose = CrazyflieLighthousePose(crazyflie_uri)

    def connect(self):
        self._cf_pose.connect()

    def close(self):
        self._cf_pose.close()

    def read_lighthouse_xy(self):
        return self._cf_pose.get_xy()

    def calibrate(self, known_room_frame_heading_rad, current_imu_yaw_rad):
        self.yaw_offset = known_room_frame_heading_rad - current_imu_yaw_rad
        self._calibrated = True
        print(f"[pose_source] Calibrated. yaw_offset = {math.degrees(self.yaw_offset):.1f} deg")

    def fuse_yaw(self, current_imu_yaw_rad):
        if not self._calibrated:
            raise RuntimeError("PoseSource.calibrate() must be called before fuse_yaw().")
        return _wrap_angle(current_imu_yaw_rad + self.yaw_offset)

    def get_pose(self, current_imu_yaw_rad):
        x, y = self.read_lighthouse_xy()
        yaw = self.fuse_yaw(current_imu_yaw_rad)
        return x, y, yaw


def _wrap_angle(angle_rad):
    return (angle_rad + math.pi) % (2 * math.pi) - math.pi


if __name__ == "__main__":
    ps = PoseSource()
    ps.calibrate(known_room_frame_heading_rad=0.0, current_imu_yaw_rad=1.2)
    test_imu_yaw = 1.4
    print("Fused yaw (rad):", ps.fuse_yaw(test_imu_yaw))
    print("Fused yaw (deg):", math.degrees(ps.fuse_yaw(test_imu_yaw)))
