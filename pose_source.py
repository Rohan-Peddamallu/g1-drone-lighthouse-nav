import math
import time
from threading import Event

import cflib.crtp
from cflib.crazyflie import Crazyflie
from cflib.crazyflie.log import LogConfig
from cflib.crazyflie.syncCrazyflie import SyncCrazyflie

"""
pose_source.py

Reads the Crazyflie drone's (x, y, yaw) position -- estimated onboard by its own
Kalman filter from the Lighthouse deck -- over radio via cflib. Because the drone
is mounted directly to the G1, this represents the robot's real-time pose.

POSITION PLANE
---------------
The 'stateEstimateZ' firmware log block flattens standard 3D SteamVR/Lighthouse
tracking (where Y is normally vertical height) into a 2D floor-plane pose:
    Room Grid Layout: +X increases RIGHT | +Y increases FORWARD into the room.
    Drone Yaw ('stateEstimate.yaw', standard CCW convention):
        0°  = Facing Right
        90° = Facing Forward
        180° / -180° = Facing Left
        -90° = Facing Backward
This is already the same convention math.atan2(dy, dx) uses (0° along +X,
increasing CCW toward +Y), so raw yaw is converted degrees->radians with no
axis inversion or rotation offset.

REQUIREMENTS
------------
    pip install cflib

Connect a Crazyradio (or Crazyradio 2.0) dongle to the machine running this
script, and set CRAZYFLIE_URI below to match your drone's radio address
(check with the `cfclient` GUI tool if unsure, or `cflib.crtp.scan_interfaces()`).
"""

# Set this to your Crazyflie's actual radio URI.
CRAZYFLIE_URI = 'radio://0/80/2M/E7E7E7E710'

class CrazyflieLighthousePose:
    """
    Connects to a Crazyflie over radio and continuously caches its latest
    onboard position estimate, which the Crazyflie's own EKF computes by
    fusing Lighthouse base-station angles with its IMU.
    """

    def __init__(self, uri):
        self.uri = uri
        self._x = None
        self._y = None
        self._z = None
        self._yaw = 0.0  # Storage variable for tracking raw drone yaw
        self._scf = None
        self._logconf = None
        self._ready = Event()
        self._last_update_time = None

    def connect(self, timeout=10.0):
        cflib.crtp.init_drivers()
        self._scf = SyncCrazyflie(self.uri, cf=Crazyflie(rw_cache='./cache'))
        self._scf.open_link()

        self._scf.cf.param.set_value("stabilizer.estimator", 2)  # Kalman

        self._logconf = LogConfig(name='Position', period_in_ms=10)
        # Position variables (stateEstimateZ values populate in mm for this firmware version)
        self._logconf.add_variable('stateEstimateZ.x', 'float')
        self._logconf.add_variable('stateEstimateZ.y', 'float')
        self._logconf.add_variable('stateEstimateZ.z', 'float')
        # Heading variable (stored in degrees natively)
        self._logconf.add_variable('stateEstimate.yaw', 'float')
        
        self._scf.cf.log.add_config(self._logconf)
        self._logconf.data_received_cb.add_callback(self._log_callback)
        self._logconf.start()

        if not self._ready.wait(timeout=timeout):
            raise RuntimeError(
                "Timed out waiting for the Crazyflie's first position sample. "
                "Check the radio link and that the Lighthouse deck has a valid pose."
            )

    def _log_callback(self, timestamp, data, logconf):
        # Scale down millimeter logs back to meters
        self._x = data['stateEstimateZ.x'] * 1e-3
        self._y = data['stateEstimateZ.y'] * 1e-3
        self._z = data['stateEstimateZ.z'] * 1e-3
        # Convert drone heading from logging degrees into standard radians
        self._yaw = math.radians(data['stateEstimate.yaw'])
        self._last_update_time = time.time()
        self._ready.set()

    def get_xy(self):
        if self._x is None or self._y is None:
            raise RuntimeError("No position data received yet. Did you call connect()?")
        return self._x, self._y

    def get_raw_yaw(self):
        return self._yaw

    def pose_age_s(self):
        if self._last_update_time is None:
            return float("inf")
        return time.time() - self._last_update_time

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

    def pose_age_s(self):
        return self._cf_pose.pose_age_s()

    def calibrate(self, known_room_frame_heading_rad, current_imu_yaw_rad):
        self.yaw_offset = known_room_frame_heading_rad - current_imu_yaw_rad
        self._calibrated = True
        print(f"[pose_source] Calibrated. yaw_offset = {math.degrees(self.yaw_offset):.1f} deg")

    def fuse_yaw(self, current_imu_yaw_rad):
        if not self._calibrated:
            raise RuntimeError("PoseSource.calibrate() must be called before fuse_yaw().")
        return _wrap_angle(current_imu_yaw_rad + self.yaw_offset)

    def get_pose(self, current_imu_yaw_rad=None):
        """
        Retrieves the fused pose. If current_imu_yaw_rad is omitted or explicitly 0.0,
        it automatically falls back to utilizing the live yaw from the Crazyflie,
        properly processing it through the wrap and calibration offset layer.
        """
        x, y = self.read_lighthouse_xy()
        
        # Fall back to using the native drone yaw if no custom external IMU value is supplied
        if current_imu_yaw_rad is None or current_imu_yaw_rad == 0.0:
            raw_drone_yaw = self._cf_pose.get_raw_yaw()
            # CALIBRATION FIX: Ensure the drone's native angle passes through offsets if calibrated
            if self._calibrated:
                yaw = _wrap_angle(raw_drone_yaw + self.yaw_offset)
            else:
                yaw = raw_drone_yaw
        else:
            yaw = self.fuse_yaw(current_imu_yaw_rad)
            
        return x, y, yaw


def _wrap_angle(angle_rad):
    return (angle_rad + math.pi) % (2 * math.pi) - math.pi


if __name__ == "__main__":
    ps = PoseSource()
    ps.connect()
    try:
        while True:
            x, y, yaw = ps.get_pose()
            print(f"X: {x:+.3f}m | Y: {y:+.3f}m | Yaw: {math.degrees(yaw):+.1f}°")
            time.sleep(0.1)
    except KeyboardInterrupt:
        ps.close()
