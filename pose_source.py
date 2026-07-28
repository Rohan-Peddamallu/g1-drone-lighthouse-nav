import math
import threading
import time
from threading import Event, Thread

import cflib.crtp
from cflib.crazyflie import Crazyflie
from cflib.crazyflie.log import LogConfig
from cflib.crazyflie.syncCrazyflie import SyncCrazyflie

# Two module-level locks, both required because cflib's radio driver is not
# safe for concurrent access across threads or across instances sharing one
# physical dongle:
#
#   _drivers_init_lock guards cflib.crtp.init_drivers(). It must run EXACTLY
#   ONCE per process. Calling it again while another CrazyflieLighthousePose
#   still has a link open (as the reconnect path used to do on every retry)
#   re-initializes the shared driver layer out from under that live link and
#   corrupts it -- this is what made every reconnect attempt fail instantly
#   with "Too many packets lost" instead of a fresh timeout.
#
#   _usb_lock serializes open_link()/close_link() across ALL instances. Two
#   drones on one Crazyradio share one USB context; opening/closing one from
#   a background reconnect thread while another thread (e.g. the main thread
#   tearing down on Ctrl-C) touches the same context with no lock is a race
#   at the libusb level, not just the Python level -- it crashed the process
#   with `usbi_mutex_lock: Assertion ... failed. Aborted (core dumped)`.
_drivers_init_lock = threading.Lock()
_drivers_initialized = False
_usb_lock = threading.Lock()


def _ensure_drivers_initialized():
    global _drivers_initialized
    with _drivers_init_lock:
        if not _drivers_initialized:
            cflib.crtp.init_drivers()
            _drivers_initialized = True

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

# Radio URI for the second Crazyflie riding on the obstacle to avoid. Needs
# its own Crazyradio dongle (or a second address on a dongle that supports
# multiple simultaneous links) since it's tracked concurrently with the
# robot-mounted drone above.
OBSTACLE_CRAZYFLIE_URI = 'radio://0/80/2M/E7E7E7E720'

class CrazyflieLighthousePose:
    """
    Connects to a Crazyflie over radio and continuously caches its latest
    onboard position estimate, which the Crazyflie's own EKF computes by
    fusing Lighthouse base-station angles with its IMU.
    """

    def __init__(self, uri, log_period_ms=10, cache_dir=None):
        self.uri = uri
        # Each Crazyflie needs its OWN log/TOC cache. Sharing one directory
        # between two concurrent links makes their log-config IDs collide,
        # which surfaces as "Error no LogEntry to handle id=N" and dropped
        # callbacks. Default derives a per-drone dir from the radio address.
        self.cache_dir = cache_dir or f"./cache/{uri.rsplit('/', 1)[-1]}"
        # Lower rates cost dongle bandwidth. With two drones sharing a single
        # Crazyradio, 100 Hz each (period 10 ms) saturates the link and throws
        # "Too many packets lost" -- the obstacle drone does not need that.
        self.log_period_ms = log_period_ms
        self._x = None
        self._y = None
        self._z = None
        self._yaw = 0.0  # Storage variable for tracking raw drone yaw
        self._scf = None
        self._logconf = None
        self._ready = Event()
        self._last_update_time = None
        # Auto-reconnect state. Measured on hardware across three runs: the
        # robot link is stable for the whole ~10 s setup phase, during which it
        # is the ONLY link open. The obstacle link opens at the end of setup,
        # and "Too many packets lost" follows 4-13 s later, every time, with
        # both drones stationary. The trigger is therefore two simultaneous
        # links on ONE Crazyradio, not motion and not raw bandwidth -- halving
        # the combined log rate from 120 to 60 pkt/s did not change it, because
        # the cost is the dongle retuning its address register between links,
        # which scales with the number of link SWITCHES rather than payload.
        # The real fix is a second dongle (OBSTACLE_CRAZYFLIE_URI -> radio://1/).
        # Until then, reconnecting turns a permanently dead link into a hold of
        # a few seconds, while the staleness guards keep the robot stopped.
        self._closing = False
        self._reconnects = 0
        self._reconnect_thread = None

    def connect(self, timeout=10.0):
        self._open()
        if not self._ready.wait(timeout=timeout):
            raise RuntimeError(
                "Timed out waiting for the Crazyflie's first position sample. "
                "Check the radio link and that the Lighthouse deck has a valid pose."
            )

    def _open(self):
        import os
        os.makedirs(self.cache_dir, exist_ok=True)

        # Once per PROCESS, not once per connect. Re-running this while another
        # instance's link is live corrupts the shared driver state (see the
        # module-level comment above).
        _ensure_drivers_initialized()

        with _usb_lock:
            self._scf = SyncCrazyflie(self.uri, cf=Crazyflie(rw_cache=self.cache_dir))
            self._open_link_bounded()

            # Fires on an unexpected drop (not on a clean close_link).
            self._scf.cf.connection_lost.add_callback(self._on_connection_lost)

            self._scf.cf.param.set_value("stabilizer.estimator", 2)  # Kalman

            # A fresh LogConfig per connection: the old one is bound to the dead
            # link's log engine, and re-adding it is what produces the
            # "Error no LogEntry to handle id=N" messages.
            self._logconf = LogConfig(name='Position', period_in_ms=self.log_period_ms)
            # Position variables (stateEstimateZ values populate in mm for this firmware version)
            self._logconf.add_variable('stateEstimateZ.x', 'float')
            self._logconf.add_variable('stateEstimateZ.y', 'float')
            self._logconf.add_variable('stateEstimateZ.z', 'float')
            # Heading variable (stored in degrees natively)
            self._logconf.add_variable('stateEstimate.yaw', 'float')

            self._scf.cf.log.add_config(self._logconf)
            self._logconf.data_received_cb.add_callback(self._log_callback)
            self._logconf.start()

    def _open_link_bounded(self, timeout=8.0):
        """SyncCrazyflie.open_link() has NO timeout of its own -- if the radio
        never signals success or failure, it blocks forever. Observed on
        hardware: it hung inside this call while _usb_lock was held, which
        deadlocked every OTHER instance's reconnect (they all need the same
        lock to touch their own dead link, and it was never going to be
        released). Running the call in a worker thread and bounding the join()
        means _usb_lock is held for at most `timeout`, not indefinitely -- a
        hang now surfaces as a clear TimeoutError instead of freezing the
        whole process with no feedback until Ctrl-C.

        Caveat: if the background attempt eventually succeeds AFTER we give up
        on it, that stray link is not tracked or cleaned up here. cflib's
        blocking API gives no way to cancel an in-flight open_link(). This
        trades a guaranteed-forever hang for a bounded, visible failure --
        it does not fix the dongle contention causing the hang in the first
        place. That needs a second Crazyradio (see OBSTACLE_CRAZYFLIE_URI).
        """
        errors = []

        def _do_open():
            try:
                self._scf.open_link()
            except Exception as e:  # noqa: BLE001
                errors.append(e)

        opener = Thread(target=_do_open, daemon=True)
        opener.start()
        opener.join(timeout=timeout)
        if opener.is_alive():
            raise TimeoutError(
                f"open_link() on {self.uri} did not complete within "
                f"{timeout:.0f}s -- dongle is likely congested or wedged "
                f"(two links sharing one Crazyradio). The attempt may still "
                f"be running in the background; treating this as a failed "
                f"connect.")
        if errors:
            raise errors[0]

    def _on_connection_lost(self, uri, msg):
        if self._closing:
            return
        print(f"[pose_source] link lost on {uri}: {msg} -- reconnecting")
        if self._reconnect_thread is not None and self._reconnect_thread.is_alive():
            return
        self._reconnect_thread = Thread(target=self._reconnect_loop, daemon=True)
        self._reconnect_thread.start()

    def _reconnect_loop(self, max_attempts=100):
        """Retry the link with backoff. Runs off the control thread.

        Deliberately does NOT touch the cached pose: pose_age_s() keeps
        growing while the link is down, so the controllers' staleness guards
        hold the robot stopped rather than acting on a frozen position.
        """
        delay = 0.5
        for attempt in range(1, max_attempts + 1):
            if self._closing:
                return
            time.sleep(delay)
            # Re-check: close() may have set this WHILE we were sleeping.
            # Without this, close()'s join() can return concurrently with this
            # thread proceeding to _open() on a dongle close() is tearing down.
            if self._closing:
                return
            try:
                with _usb_lock:
                    try:
                        self._scf.close_link()
                    except Exception:  # noqa: BLE001 - link is already gone
                        pass
                self._open()
                self._reconnects += 1
                print(f"[pose_source] reconnected to {self.uri} "
                      f"(attempt {attempt}, {self._reconnects} total this run)")
                return
            except Exception as e:  # noqa: BLE001
                print(f"[pose_source] reconnect attempt {attempt} failed: {e}")
                delay = min(2.0, delay * 1.5)

    @property
    def reconnects(self):
        return self._reconnects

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
        # Set first: makes the reconnect loop return at its next wakeup and
        # stops _on_connection_lost from starting a new one.
        self._closing = True
        # Join before touching link/USB state below -- otherwise a reconnect
        # attempt in flight on another thread can be mid-open_link()/
        # close_link() on the SAME dongle while this thread tears it down
        # concurrently. That race is what produced
        # `usbi_mutex_lock: Assertion ... failed. Aborted (core dumped)`.
        if self._reconnect_thread is not None:
            self._reconnect_thread.join(timeout=5.0)
        if self._logconf is not None:
            try:
                self._logconf.stop()
            except Exception:  # noqa: BLE001
                pass
        if self._scf is not None:
            with _usb_lock:
                try:
                    self._scf.close_link()
                except Exception:  # noqa: BLE001
                    pass


class PoseSource:
    def __init__(self, crazyflie_uri=CRAZYFLIE_URI, log_period_ms=10):
        self.yaw_offset = 0.0
        self._calibrated = False
        self._cf_pose = CrazyflieLighthousePose(crazyflie_uri,
                                                log_period_ms=log_period_ms)

    def connect(self):
        self._cf_pose.connect()

    def close(self):
        self._cf_pose.close()

    def read_lighthouse_xy(self):
        return self._cf_pose.get_xy()

    def pose_age_s(self):
        return self._cf_pose.pose_age_s()

    @property
    def reconnects(self):
        return self._cf_pose.reconnects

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
    import sys

    # Usage:
    #   python3 pose_source.py             -> robot-mounted drone (CRAZYFLIE_URI)
    #   python3 pose_source.py obstacle    -> obstacle drone (OBSTACLE_CRAZYFLIE_URI)
    #   python3 pose_source.py radio://... -> any explicit URI
    arg = sys.argv[1] if len(sys.argv) > 1 else None
    if arg is None:
        uri, label = CRAZYFLIE_URI, "robot"
    elif arg == "obstacle":
        uri, label = OBSTACLE_CRAZYFLIE_URI, "obstacle"
    else:
        uri, label = arg, "custom"

    print(f"[pose_source] Connecting to {label} drone at {uri} ...")
    ps = PoseSource(crazyflie_uri=uri)
    ps.connect()
    print(f"[pose_source] Link up. Streaming {label} pose (Ctrl-C to stop).")
    try:
        while True:
            x, y, yaw = ps.get_pose()
            print(f"[{label}] X: {x:+.3f}m | Y: {y:+.3f}m | "
                  f"Yaw: {math.degrees(yaw):+.1f}° | age: {ps.pose_age_s()*1e3:.0f}ms")
            time.sleep(0.1)
    except KeyboardInterrupt:
        ps.close()
