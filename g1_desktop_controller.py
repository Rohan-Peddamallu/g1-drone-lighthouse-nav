#!/usr/bin/env python3
"""Turn-then-walk autopilot for the G1: face the goal, then walk straight to it.

Usage:  python3 g1_desktop_controller.py <goal_x> <goal_y>

Pairs with the g1_velocity C++ gateway node:
  - g1_velocity clamps velocities and runs a 500 ms watchdog. Whenever this
    script stops publishing (arrival, pose failure, Ctrl-C, crash), the
    gateway issues StopMove. Silence == stop, so there is no shutdown burst
    and no "stream zeros forever" logic here. -0.8  meter x direction to 1.2 same for y 

Frames:
  - Pose (x, y, yaw) is in the ROOM frame from the head-mounted Crazyflie
    (yaw: 0 = +X/right, pi/2 = +Y/forward, CCW-positive).
  - The robot's forward axis may not match the drone's y8w zero. Calibrate
    MOUNT_YAW_OFFSET_RAD once: command pure forward (vx 0.1) for ~2 s, then
    offset = atan2(dy, dx) of the traveled path minus the reported yaw.

Obstacle avoidance:
  - A second Crazyflie (OBSTACLE_CRAZYFLIE_URI in pose_source.py) rides on
    the obstacle and reports its (x, y) in the same room frame.
  - Avoidance is a CONTINUOUS velocity projection, not a stop/go override.
    With barrier h = dist - SAFE_DIST_M, the safe velocity set is the
    half-plane {v : away_hat . v >= -CBF_ALPHA * h}; the goal-seeking command
    is projected onto it every tick. The allowed approach rate scales with
    clearance and reaches zero exactly at the boundary, so the command
    rotates to run tangent to the boundary instead of colliding with a hard
    stop. Inside the boundary (h < 0) the same expression commands outward
    motion, so recovery needs no separate state.
  
    There is deliberately no least-restrictive "BLOCKED" mode: the filter is
    always on and always smooth. The only hard stop left is a sensor-
    integrity hold when the obstacle pose goes stale.
"""

import math
import sys
import csv
import time

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import TwistStamped

from pose_source import PoseSource, CrazyflieLighthousePose, OBSTACLE_CRAZYFLIE_URI

MOUNT_YAW_OFFSET_RAD = 0.0

# --- Obstacle avoidance geometry -------------------------------------------
# The obstacle is modeled as an infinite-height cylinder centered on the
# obstacle drone's (x, y). All radii below are CENTER-TO-CENTER distances
# between the two drones' reported positions, so the robot's own footprint
# has to be counted too -- the pose we compare against is the Crazyflie on
# the G1's head, i.e. the robot's center axis.
OBSTACLE_RADIUS_M = 0.5      # 8 in cylinder
ROBOT_RADIUS_M = 0.25           # G1 half-width incl. foot swing during gait
COLLISION_DIST_M = OBSTACLE_RADIUS_M + ROBOT_RADIUS_M   # ~0.45 m: surfaces touch

# Boundary the velocity is projected against. This is the surface the robot
# is allowed to graze but not cross -- not a stop radius. The margin over
# COLLISION_DIST_M absorbs pose noise and the one-tick (100 ms) control delay.
SAFE_DIST_M = COLLISION_DIST_M + 0.10                   # ~0.55 m

# CBF relaxation rate, 1/s. The projection enforces
#     d/dt(d - SAFE_DIST_M) >= -CBF_ALPHA * (d - SAFE_DIST_M),
# i.e. the robot may close on the boundary no faster than CBF_ALPHA times its
# current clearance. Larger = approach the boundary faster and brake later;
# smaller = veer earlier and more gently. At 1.5 the allowed approach rate at
# 0.30 m of clearance is 0.45 m/s, just under a full-speed march.
CBF_ALPHA = 1.5

# Influence radius for the symmetry-breaking bias below. The projection itself
# is always active -- this only controls where the robot starts *choosing a
# side*, which it must do before the geometry goes head-on.
OBSTACLE_SAFETY_M = SAFE_DIST_M + 0.45                  # ~1.00 m

# Tangential bias. The projection alone deadlocks in the exactly-head-on case:
# with the goal directly behind the cylinder the desired velocity is
# antiparallel to away_hat, so its projection has no tangential component and
# the robot creeps to a stop on the boundary. This term breaks that symmetry
# toward whichever side is closer to the goal heading. It is a tie-breaker,
# not the avoidance mechanism -- the projection is what guarantees clearance,
# so this can stay small.
OBSTACLE_TANGENT_GAIN = 0.6

# Radio budget. Both drones share ONE Crazyradio, and the dongle time-slices
# between links -- combined packet rate is what triggers "Too many packets
# lost". Hardware runs died after 13 s and 4 s at 100 Hz robot + 20 Hz
# obstacle (120 pkt/s).
#
# The control loop is 10 Hz, so 100 Hz robot logging was 10x oversampled and
# bought nothing. These rates halve the load to 60 pkt/s while staying well
# above what the controller consumes:
#   robot    50 Hz -> 5 samples per control tick
#   obstacle 10 Hz -> 1 per tick, and 5 samples of margin before the 0.5 s
#                     staleness guard trips (the obstacle is stationary)
ROBOT_LOG_PERIOD_MS = 20        # 50 Hz (was 10 ms / 100 Hz)
OBSTACLE_LOG_PERIOD_MS = 100    # 10 Hz (was 50 ms / 20 Hz)
OBSTACLE_POSE_MAX_AGE_S = 0.5   # ignore stale obstacle pose (lost radio link)

KP_LINEAR = 0.3        # m/s per meter of remaining distance
KP_ANGULAR = 0.6       # rad/s per rad of heading error
MAX_SPEED = 0.6        # must exceed MIN_SPEED; g1_velocity clamps at 0.7
MAX_YAW_SPEED = 0.7    # below g1_velocity's max_vyaw clamp (0.8)

# Hardware-observed deadband: below ~0.5 the G1's gait generator doesn't
# trigger stepping -- the robot just leans. Commands are floored here, which
# makes the approach effectively bang-bang. If your g1_loco_client exposes a
# continuous-gait / balance-mode call, enable it in g1_velocity and these
# floors can drop to ~0.05.
MIN_SPEED = 0.5

# Measured on hardware: wz = 0.70 rotates the robot, wz = 0.50 does not move
# it at all. With the floor at 0.50 the controller deadlocks -- at ~48 deg of
# error KP_ANGULAR lands exactly on the floor, the robot doesn't turn, and the
# error never shrinks. Floored above the observed threshold instead.
MIN_YAW_SPEED = 0.65

ALIGN_TOL_RAD = math.radians(10.0)   # enter MARCH inside this
DRIFT_TOL_RAD = math.radians(25.0)   # fall back to ALIGN outside this
GOAL_TOL_M = 0.10
ARRIVE_TICKS = 5
RATE_HZ = 10.0

# Patrol mode only: if a goal (e.g. a randomly sampled one) sits unreachable
# too close to the obstacle and stays held this long, give up on it and pick
# the next one rather than waiting forever for the obstacle to move.
PATROL_STALL_TIMEOUT_S = 20.0


def clamp_with_floor(value, floor, ceiling):
    v = max(-ceiling, min(ceiling, value))
    if 0.0 < v < floor:
        return floor
    if -floor < v < 0.0:
        return -floor
    return v


class CircleBarrier:
    """Analytic barrier for a cylindrical obstacle.

        h(p)        = ||p - p_obs|| - SAFE_DIST_M
        grad_p h(p) = away_hat        (unit vector, points away from obstacle)

    Barrier contract (see PNCBFBarrier below for the learned drop-in):
    __call__(x, y, ox, oy) -> (h, (dh_dx, dh_dy)) or None when h is undefined.
    The gradient need NOT be unit length -- the filter normalizes.
    """

    name = 'analytic-circle'

    def __call__(self, x, y, ox, oy):
        away_x, away_y = x - ox, y - oy
        dist = math.hypot(away_x, away_y)
        if dist < 1e-3:
            # Poses coincide: no meaningful gradient direction exists.
            return None
        return dist - SAFE_DIST_M, (away_x / dist, away_y / dist)


class PNCBFBarrier:
    """Adapter for the learned policy-neural CBF from the rlproject repo.

    NOT WIRED UP YET -- the repo was unreachable when this was written
    (private, and the local gh CLI is authenticated as a different account).
    This documents the exact contract the filter needs so the adapter is a
    small edit once the code is available.

    Required, same signature as CircleBarrier:
        __call__(x, y, ox, oy) -> (h, (dh_dx, dh_dy)) | None

      h        : scalar, > 0 outside the safe boundary, < 0 inside. Sign
                 convention matters -- if the network emits the opposite
                 convention (h < 0 = safe, common in some CBF codebases),
                 negate both h and the gradient here, not in the filter.
      dh_dx/dy : gradient of h w.r.t. the ROBOT's room-frame position, from
                 autodiff. Need not be unit length; the filter normalizes and
                 divides the alpha term by ||grad_h|| so the result is
                 invariant to how the network scales its output.

    Open questions to resolve against the repo:
      - State vector the network expects. If h depends on yaw or velocity as
        well as position, the filter's assumption that the barrier is a
        function of position alone breaks: d/dt h then picks up terms this
        projection does not model, and the guarantee is lost. That is the one
        mismatch that needs a real fix rather than an adapter.
      - Frame and units. This controller works in the room frame in metres;
        the policy was likely trained in a normalized or robot-centric frame.
      - Dynamics the PNCBF was trained against. A barrier certified for the
        training dynamics does not transfer to this unicycle-with-deadband
        plant for free -- MIN_SPEED in particular means the realizable input
        set here is not the one the network assumes.
      - Latency at 10 Hz. A forward + backward pass per tick is fine on CPU,
        but jit/warmup on the first call must happen in __init__, not in the
        control loop.
    """

    name = 'pncbf'

    def __init__(self, *_args, **_kwargs):
        raise NotImplementedError(
            'PNCBFBarrier is a documented stub. Provide the rlproject repo '
            '(clone it locally and point me at the path) and this becomes a '
            'thin wrapper over its barrier network.')


class G1TurnWalkAutopilot(Node):
    def __init__(self, goal_x, goal_y, barrier=None, log_csv=None,
                 waypoints=None, patrol=False, goal_fn=None):
        super().__init__('g1_turn_walk_autopilot')

        # Patrol mode: instead of exiting on arrival, pick the next goal and
        # keep going. Two sources, checked in this order on each arrival:
        #   goal_fn     -- callable(node) -> (x, y), e.g. a random-point
        #                  sampler that reject-samples against
        #                  node.obstacle_pose -- called with THIS node so it
        #                  can see the live obstacle link, which is why the
        #                  very first goal is resolved further down, after
        #                  obstacle_pose is connected, not here.
        #   waypoints   -- fixed list, cycled in order
        # goal_x/goal_y still drive the control loop either way.
        self.goal_fn = goal_fn
        self.waypoints = list(waypoints) if waypoints else None
        self.patrol = patrol
        self.waypoint_idx = 0

        self.goal_x = goal_x
        self.goal_y = goal_y

        self._log_file = None
        self._log_writer = None
        if log_csv:
            self._log_file = open(log_csv, 'w', newline='')
            self._log_writer = csv.writer(self._log_file)
            self._log_writer.writerow(
                ['t', 'x', 'y', 'yaw_deg', 'obstacle_x', 'obstacle_y',
                 'state', 'vx', 'wz'])
            self.get_logger().info(f'Logging trajectory to {log_csv}')

        # Swap in a learned PNCBF here; the filter never inspects the type.
        self.barrier = barrier or CircleBarrier()
        self.get_logger().info(f'Barrier: {getattr(self.barrier, "name", type(self.barrier).__name__)}')

        self.pose_source = PoseSource(log_period_ms=ROBOT_LOG_PERIOD_MS)
        self.pose_source.connect()
        time.sleep(0.5)
        self.pose_source.calibrate(known_room_frame_heading_rad=0.0,
                                   current_imu_yaw_rad=0.0)

        # 20 Hz is plenty for an obstacle position and leaves radio bandwidth
        # for the robot's own pose -- both links share one Crazyradio unless
        # you add a second dongle (then use radio://1/... for this one).
        self.obstacle_pose = CrazyflieLighthousePose(
            OBSTACLE_CRAZYFLIE_URI, log_period_ms=OBSTACLE_LOG_PERIOD_MS)
        self.obstacle_pose.connect()
        time.sleep(0.5)  # let the first obstacle pose sample arrive

        # Resolve the initial goal now that obstacle_pose is live, so a
        # goal_fn sampler can reject-sample against a real obstacle fix
        # instead of guessing blind on the very first call.
        if self.goal_fn is not None:
            self.goal_x, self.goal_y = self.goal_fn(self)
        elif self.waypoints:
            self.goal_x, self.goal_y = self.waypoints[0]

        self.state = 'ALIGN'
        self.arrived_ticks = 0
        self._goal_set_time = time.monotonic()

        # True when the obstacle pose can't be trusted (stale link / degenerate
        # geometry). Distinct from "blocked": blind means hold completely,
        # blocked means walk the escape heading.
        self.obstacle_blind = False

        self.cmd_pub = self.create_publisher(TwistStamped, '/cmd_vel', 10)
        self.timer = self.create_timer(1.0 / RATE_HZ, self.control_loop)
        self.get_logger().info(
            f'Targeting ({self.goal_x:.2f}, {self.goal_y:.2f})')

    def safe_velocity(self, x, y, ex, ey):
        """Goal-seeking velocity projected onto the obstacle-safe half-plane.

        Returns (target_angle, speed) as a room-frame velocity command. There
        is no blocked/unblocked switch: the projection modulates the command
        continuously, and the allowed approach rate falls to zero exactly at
        SAFE_DIST_M, so the velocity rotates to graze the boundary rather than
        stopping against it.

        Sets self.obstacle_blind when the obstacle pose is untrustworthy --
        that is a sensor-integrity hold, not part of the control law.
        """
        self.obstacle_blind = False

        goal_dist = math.hypot(ex, ey)
        goal_hat_x, goal_hat_y = ex / goal_dist, ey / goal_dist
        goal_angle = math.atan2(goal_hat_y, goal_hat_x)

        # Nominal command: straight at the goal, P-controlled on distance.
        speed_nom = min(MAX_SPEED, KP_LINEAR * goal_dist)
        vx, vy = speed_nom * goal_hat_x, speed_nom * goal_hat_y

        age = self.obstacle_pose.pose_age_s()
        if age > OBSTACLE_POSE_MAX_AGE_S:
            # Can't see the obstacle -> can't prove any velocity is safe.
            self.get_logger().warn(
                f'Obstacle pose stale ({age:.2f} s old) -- holding.',
                throttle_duration_sec=2.0)
            self.obstacle_blind = True
            return goal_angle, 0.0

        ox, oy = self.obstacle_pose.get_xy()
        obstacle_dist = math.hypot(x - ox, y - oy)

        # The barrier is the ONLY obstacle-specific knowledge in this filter:
        # everything below works off (h, grad_h) alone, which is what lets a
        # learned PNCBF replace CircleBarrier without touching the projection.
        barrier = self.barrier(x, y, ox, oy)
        if barrier is None:
            self.get_logger().error(
                'Barrier undefined at this pose (obstacle coincides?) -- holding.')
            self.obstacle_blind = True
            return goal_angle, 0.0
        h, (grad_x, grad_y) = barrier

        grad_norm = math.hypot(grad_x, grad_y)
        if grad_norm < 1e-6:
            # Vanishing gradient: no direction reduces the barrier, so no
            # velocity can be certified. Learned barriers can do this at
            # saddle points; the analytic one cannot.
            self.get_logger().error(
                'Barrier gradient vanished -- holding.')
            self.obstacle_blind = True
            return goal_angle, 0.0
        away_hat_x, away_hat_y = grad_x / grad_norm, grad_y / grad_norm

        # Tangent on whichever side points more toward the goal.
        tan_x, tan_y = -away_hat_y, away_hat_x
        if tan_x * goal_hat_x + tan_y * goal_hat_y < 0.0:
            tan_x, tan_y = -tan_x, -tan_y

        # Symmetry-breaking bias, faded in over the influence radius and out
        # again as the goal closes (so it can't stop the robot converging on a
        # goal that sits near the cylinder).
        if obstacle_dist < OBSTACLE_SAFETY_M:
            closeness = (OBSTACLE_SAFETY_M - obstacle_dist) / OBSTACLE_SAFETY_M
            goal_fade = min(1.0, goal_dist / OBSTACLE_SAFETY_M)
            bias = OBSTACLE_TANGENT_GAIN * closeness * goal_fade * speed_nom
            vx += bias * tan_x
            vy += bias * tan_y

        # --- projection onto {v : grad_h . v >= -CBF_ALPHA * h} ------------
        # h < 0 means already inside the boundary; the limit then goes
        # positive, so the same projection commands outward motion. Recovery
        # and avoidance are the same expression, which is why no escape state
        # is needed. Written against the UNIT gradient, so the correction
        # magnitude is in m/s regardless of how the barrier scales its output.
        approach = away_hat_x * vx + away_hat_y * vy
        limit = -CBF_ALPHA * h / grad_norm
        if approach < limit:
            correction = limit - approach
            vx += correction * away_hat_x
            vy += correction * away_hat_y
            bend = (math.atan2(vy, vx) - goal_angle + math.pi) % (2 * math.pi) - math.pi
            self.get_logger().warn(
                f'OBSTACLE ({ox:+.2f}, {oy:+.2f}) dist {obstacle_dist:.2f} m '
                f'(h {h:+.2f}) -- projected {math.degrees(bend):+.1f} deg off '
                f'goal heading, speed {math.hypot(vx, vy):.2f} m/s',
                throttle_duration_sec=0.5)
        else:
            self.get_logger().info(
                f'OBSTACLE ({ox:+.2f}, {oy:+.2f}) dist {obstacle_dist:.2f} m -- clear',
                throttle_duration_sec=1.0)

        speed = math.hypot(vx, vy)
        if speed < 1e-6:
            return goal_angle, 0.0

        # --- second projection, in DIRECTION space, at the realized speed ---
        # The half-plane projection above assumes speed is freely scalable. It
        # is not: the gait floors forward motion at MIN_SPEED, so a command the
        # projection wanted slowed to 0.2 m/s gets walked at 0.5 m/s and
        # overshoots the boundary. At a fixed speed s the constraint
        # away_hat . v >= -CBF_ALPHA*h becomes a bound on DIRECTION alone:
        # the velocity must lie within a cone of half-angle arccos(-a*h/s)
        # about away_hat. Clamping into that cone is again a projection, and
        # unlike the magnitude version it always has a feasible answer -- which
        # is what keeps the robot moving instead of deadlocking on the floor.
        realized = clamp_with_floor(speed, MIN_SPEED, MAX_SPEED)
        away_angle = math.atan2(away_hat_y, away_hat_x)
        psi = (math.atan2(vy, vx) - away_angle + math.pi) % (2 * math.pi) - math.pi

        # grad_h . v = realized * ||grad_h|| * cos(psi), so the fixed-speed
        # constraint is a bound on psi alone -- a cone about grad_h. For the
        # circle barrier ||grad_h|| == 1 and this is a cone about away_hat.
        cos_min = -CBF_ALPHA * h / (realized * grad_norm)
        if cos_min > 1.0:
            # Deep inside the boundary: no direction at this speed satisfies
            # the barrier. Best available is straight out.
            return away_angle, realized
        psi_max = math.acos(max(-1.0, cos_min))
        if abs(psi) > psi_max:
            psi = math.copysign(psi_max, psi)

        return (away_angle + psi + math.pi) % (2 * math.pi) - math.pi, realized

    def march_is_safe(self, x, y, heading, speed):
        """Would walking at `speed` along the CURRENT heading violate the CBF?

        The projection returns a velocity the robot cannot always realize: it
        is nonholonomic (it must turn before it can translate) and its gait
        floors forward motion at MIN_SPEED. So the realized command is checked
        against the same constraint, using actual heading rather than desired.
        Returns True when it is safe to step.
        """
        if self.obstacle_blind:
            return False
        try:
            ox, oy = self.obstacle_pose.get_xy()
        except RuntimeError:
            return False
        barrier = self.barrier(x, y, ox, oy)
        if barrier is None:
            return False
        h, (grad_x, grad_y) = barrier
        approach = speed * (grad_x * math.cos(heading)
                            + grad_y * math.sin(heading))
        return approach >= -CBF_ALPHA * h

    def publish(self, vx, wz):
        msg = TwistStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'base_link'
        msg.twist.linear.x = vx
        msg.twist.angular.z = wz
        self.cmd_pub.publish(msg)

        if self._log_writer is not None:
            try:
                ox, oy = self.obstacle_pose.get_xy()
            except RuntimeError:
                ox, oy = float('nan'), float('nan')
            self._log_writer.writerow([
                f'{time.monotonic():.3f}', f'{self._last_x:.4f}',
                f'{self._last_y:.4f}', f'{math.degrees(self._last_yaw):.2f}',
                f'{ox:.4f}', f'{oy:.4f}', self.state, f'{vx:.3f}', f'{wz:.3f}'])

    def _advance_patrol_goal(self):
        if self.goal_fn is not None:
            self.goal_x, self.goal_y = self.goal_fn(self)
        else:
            self.waypoint_idx = (self.waypoint_idx + 1) % len(self.waypoints)
            self.goal_x, self.goal_y = self.waypoints[self.waypoint_idx]
        self.arrived_ticks = 0
        self.state = 'ALIGN'
        self._goal_set_time = time.monotonic()

    def control_loop(self):
        try:
            x, y, yaw = self.pose_source.get_pose()
        except Exception as e:  # noqa: BLE001
            # Publish nothing: the g1_velocity watchdog stops the robot.
            self.get_logger().error(f'Pose read failed: {e}')
            return
        self._last_x, self._last_y, self._last_yaw = x, y, yaw

        ex = self.goal_x - x
        ey = self.goal_y - y
        dist = math.hypot(ex, ey)

        # Arrival: go quiet while confirming. The watchdog halts the robot
        # within 500 ms; if this was a glitchy pose sample, control resumes
        # from a standing stop, which is always safe.
        patrolling = self.patrol and (self.goal_fn is not None or self.waypoints)

        if dist < GOAL_TOL_M:
            self.arrived_ticks += 1
            if self.arrived_ticks >= ARRIVE_TICKS:
                self.get_logger().info(
                    f'Arrived at ({x:.2f}, {y:.2f}), dist {dist:.2f} m.')
                if patrolling:
                    self._advance_patrol_goal()
                    self.get_logger().info(
                        f'Patrol: next goal ({self.goal_x:.2f}, {self.goal_y:.2f})')
                    return
                self.timer.cancel()
                raise SystemExit
            self.get_logger().info(
                f'In arrival radius ({dist:.2f} m), confirming '
                f'{self.arrived_ticks}/{ARRIVE_TICKS}')
            return
        self.arrived_ticks = 0

        # A goal that's unreachable (too close to the obstacle) or otherwise
        # stuck would hold forever without this -- fine for a single fixed
        # goal, but a demo generating new goals forever needs to move on.
        if (patrolling and
                time.monotonic() - self._goal_set_time > PATROL_STALL_TIMEOUT_S):
            self.get_logger().warn(
                f'Goal ({self.goal_x:.2f}, {self.goal_y:.2f}) not reached '
                f'after {PATROL_STALL_TIMEOUT_S:.0f} s -- picking a new one.')
            self._advance_patrol_goal()
            return

        # Unreachable goal: the obstacle sits so close to the goal that every
        # arrival-eligible pose is inside the safety boundary. The projection
        # would happily orbit forever, so this is detected explicitly rather
        # than left to grind. If the obstacle moves off, it clears itself.
        #
        # GOAL_TOL_M is added because arrival triggers anywhere in that radius
        # around the goal, so the nearest arrival-eligible point sits that much
        # closer to the obstacle than the goal itself.
        #
        # Age is checked here rather than reusing self.obstacle_blind, which
        # safe_velocity() only writes further down this same tick -- reading it
        # above that call would test the PREVIOUS tick's link state.
        if self.obstacle_pose.pose_age_s() <= OBSTACLE_POSE_MAX_AGE_S:
            try:
                gox, goy = self.obstacle_pose.get_xy()
                goal_obs_dist = math.hypot(self.goal_x - gox, self.goal_y - goy)
            except RuntimeError:
                goal_obs_dist = float('inf')
            if goal_obs_dist < SAFE_DIST_M + GOAL_TOL_M:
                self.get_logger().error(
                    f'Goal ({self.goal_x:.2f}, {self.goal_y:.2f}) is '
                    f'{goal_obs_dist:.2f} m from the obstacle, inside the '
                    f'{SAFE_DIST_M + GOAL_TOL_M:.2f} m boundary+tolerance '
                    f'radius -- UNREACHABLE, holding.',
                    throttle_duration_sec=2.0)
                self.publish(0.0, 0.0)
                return

        heading = yaw + MOUNT_YAW_OFFSET_RAD
        target_angle, speed = self.safe_velocity(x, y, ex, ey)
        yaw_error = (target_angle - heading + math.pi) % (2 * math.pi) - math.pi

        # Sensor-integrity hold: the obstacle pose is untrustworthy, so no
        # velocity can be certified. Not a control mode -- just a stop.
        if self.obstacle_blind:
            self.state = 'HOLD'
            self.publish(0.0, 0.0)
            return

        if self.state == 'HOLD':
            self.state = 'ALIGN'

        if self.state == 'ALIGN':
            if abs(yaw_error) <= ALIGN_TOL_RAD:
                self.get_logger().info(
                    f'Heading locked ({math.degrees(yaw_error):+.1f} deg), '
                    f'marching.')
                self.state = 'MARCH'
                self.publish(0.0, 0.0)
                return
            wz = clamp_with_floor(KP_ANGULAR * yaw_error,
                                  MIN_YAW_SPEED, MAX_YAW_SPEED)
            self.get_logger().info(
                f'ALIGN err {math.degrees(yaw_error):+.1f} deg -> wz {wz:+.2f}',
                throttle_duration_sec=1.0)
            self.publish(0.0, wz)
        else:  # MARCH
            if abs(yaw_error) > DRIFT_TOL_RAD:
                self.get_logger().info(
                    f'Drifted {math.degrees(yaw_error):+.1f} deg, re-aligning.')
                self.state = 'ALIGN'
                self.publish(0.0, 0.0)
                return
            # safe_velocity() already returns a directly-realizable command, so
            # this only trips inside the DRIFT_TOL band where the actual
            # heading still lags the projected one. Turn toward the safe
            # heading rather than publishing zero: standing still here would
            # ping-pong ALIGN<->MARCH forever, since ALIGN considers an
            # already-aligned robot done and hands straight back.
            vx = speed
            if not self.march_is_safe(x, y, heading, vx):
                wz = clamp_with_floor(KP_ANGULAR * yaw_error,
                                      MIN_YAW_SPEED, MAX_YAW_SPEED)
                self.get_logger().warn(
                    f'MARCH at {vx:.2f} m/s would breach the boundary along '
                    f'the current heading -- turning ({math.degrees(yaw_error):+.1f} '
                    f'deg) instead.',
                    throttle_duration_sec=0.5)
                self.publish(0.0, wz)
                return
            self.get_logger().info(
                f'MARCH dist {dist:.2f} m -> vx {vx:+.2f} '
                f'(projected {speed:.2f})',
                throttle_duration_sec=1.0)
            self.publish(vx, 0.0)


def main():
    if len(sys.argv) < 3:
        print('Usage: python3 g1_desktop_controller.py <goal_x> <goal_y> [log_csv]')
        return
    log_csv = sys.argv[3] if len(sys.argv) > 3 else None
    rclpy.init()
    node = G1TurnWalkAutopilot(float(sys.argv[1]), float(sys.argv[2]), log_csv=log_csv)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, SystemExit):
        pass
    finally:
        node.pose_source.close()
        node.obstacle_pose.close()
        if node._log_file is not None:
            node._log_file.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()