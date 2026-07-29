#!/usr/bin/env python3
"""RL + PNCBF autopilot for the G1: the PPO policy proposes a velocity, the
learned neural CBF filters it, the result goes to /cmd_vel.

Usage:  python3 g1_pncbf_controller.py <goal_x> <goal_y>

Per 10 Hz tick:
    1. Crazyflie pose            -> x = (px, py, theta)      (room frame)
    2. room -> arena transform   -> x_a                      (obstacle at 2.5,2.5)
    3. get_obs(x_a, goal_a)      -> 8-dim body-frame obs
    4. PPO.predict(obs)          -> u_nom = (v, omega)       <- RL picks the velocity
    5. DeadbandCBFFilter(x_a,u)  -> u_safe = (v, omega)      <- CBF makes it safe
    6. TwistStamped              -> /cmd_vel

This REPLACES the hand-written goal-seeking and analytic circle barrier in
g1_desktop_controller.py. That node is left intact as a fallback -- it needs no
network, no checkpoint, and its barrier is valid everywhere, which this one's
is not (see LIMITS below).

Pairs with the g1_velocity C++ gateway exactly as the other node does: it clamps
velocities and runs a 500 ms watchdog, so silence == stop and there is no
shutdown burst here.

LIMITS -- read before trusting this on hardware
-----------------------------------------------
  * V is V^{h,pi}: a barrier for THIS policy. It is not a general obstacle
    barrier and means nothing applied to any other controller's output.
  * V is GOAL-CONDITIONED: V(x; g), trained over random goals. The goal is a
    parameter, not part of the dynamic state, so it contributes no term to
    d/dt V and is excluded from grad_x. set_goal() must be called before every
    filter call or the barrier certifies against the wrong intent.
  * V was trained on a 5x5 arena. Outside that box the network is
    extrapolating, so this node falls back to holding rather than trusting it.
  * V was trained with |v| <= 1.0 m/s and |omega| <= pi. The G1's limits are
    tighter, which is safe (a subset of the certified input set), but its
    MIN_SPEED gait deadband is NOT representable as a QP box -- handled by
    the two-branch enumeration in deadband_filter.DeadbandCBFFilter.
  * The spec is explicit that a learned V carries NO formal guarantee without
    NN verification. Empirically: 97.8% -> 1.2% collisions against an
    adversarial nominal policy. Treat it as a very good heuristic.
"""

import math
import sys
import time

import numpy as np
import rclpy
import torch
from rclpy.node import Node
from geometry_msgs.msg import TwistStamped

from pncbf.collect import load_policy
from pncbf.ell import OBS_CENTER, OBS_RADIUS
from pncbf.filter import OSQPFilter
from deadband_filter import DeadbandCBFFilter
from pncbf.model import VNet
from pncbf.obs import get_obs, GOAL as TRAINED_GOAL, SIZE as ARENA_SIZE
from pose_source import PoseSource, CrazyflieLighthousePose, OBSTACLE_CRAZYFLIE_URI

MOUNT_YAW_OFFSET_RAD = 0.0

VNET_PATH = 'pncbf/vnet_gc.pt'   # goal-conditioned V

# G1 actuation limits. Passed to the QP as box constraints, so the filter
# optimizes over what the robot can ACTUALLY do rather than the +/-1, +/-pi
# box the network was trained against. Tighter is safe: a subset of the
# certified input set.
MAX_SPEED = 0.6          # g1_velocity clamps at 0.7
MAX_YAW_SPEED = 0.7      # below g1_velocity's max_vyaw clamp (0.8)
MIN_SPEED = 0.5          # gait deadband; below this the robot leans, not steps
MIN_YAW_SPEED = 0.65     # measured: wz=0.50 does not rotate the robot
ALLOW_REVERSE = False    # no rear sensing, so forward-or-stop only

# CBF aggressiveness. eval.py used 0.3; lower = intervene earlier and harder.
CBF_ALPHA_GAIN = 0.3
CBF_RHO = 1e4            # QP slack weight; delta > 0 means "could not comply"

OBSTACLE_POSE_MAX_AGE_S = 0.5
ROBOT_POSE_MAX_AGE_S = 0.5

GOAL_TOL_M = 0.20
ARRIVE_TICKS = 5
RATE_HZ = 10.0

# Patrol mode only: if a goal (e.g. a randomly sampled one) never arrives --
# stuck near the arena-box edge, an unlucky QP infeasibility, etc. -- give up
# on it after this long and pick the next one rather than waiting forever.
PATROL_STALL_TIMEOUT_S = 20.0

# How far outside the trained goal we tolerate before warning (arena metres).
GOAL_DRIFT_WARN_M = 1.5
# Margin inside the arena box that still counts as "in distribution".
ARENA_MARGIN_M = 0.05

# Gate the RL policy behind a simple turn-in-place at large heading error --
# see the comment at the call site in control_loop() for why.
PNCBF_ALIGN_TOL_RAD = math.radians(35.0)
PNCBF_ALIGN_KP = 0.6


def clamp_with_floor(value, floor, ceiling):
    v = max(-ceiling, min(ceiling, value))
    if 0.0 < v < floor:
        return floor
    if -floor < v < 0.0:
        return -floor
    return v


class ArenaTransform:
    """Room frame (metres, Lighthouse) <-> arena frame the network was trained on.

    A PURE TRANSLATION that puts the obstacle drone at the arena's hardcoded
    OBS_CENTER. Translation is the only transform that works without retraining:

      * ell() and V() both bake in obstacle-at-(2.5,2.5), so the obstacle must
        land there;
      * translation leaves theta unchanged, so the heading fed to V is the real
        heading -- a rotation would need theta corrected too;
      * translation leaves all VECTORS unchanged, so the (v, omega) the filter
        returns is directly publishable in the room frame with no inverse map.

    Scale is 1:1 (both frames are metres), so the obstacle radius the network
    learned (OBS_RADIUS = 0.5 m) is what is enforced physically. That is
    slightly larger than the G1's true contact distance, i.e. conservative.
    """

    def __init__(self, obstacle_xy):
        ox, oy = obstacle_xy
        self.offset = np.asarray(OBS_CENTER, dtype=np.float64) - np.array([ox, oy])

    def to_arena(self, x, y):
        return float(x + self.offset[0]), float(y + self.offset[1])

    def in_distribution(self, ax, ay):
        """Is this arena point inside the box V was trained over?"""
        lo, hi = ARENA_MARGIN_M, ARENA_SIZE - ARENA_MARGIN_M
        return lo <= ax <= hi and lo <= ay <= hi


class G1PNCBFAutopilot(Node):
    def __init__(self, goal_x, goal_y, waypoints=None, patrol=False, goal_fn=None,
                 room_bounds=None):
        super().__init__('g1_pncbf_autopilot')

        # Patrol mode: instead of exiting on arrival, pick the next goal and
        # keep going. Two sources, checked in this order on each arrival:
        #   goal_fn     -- callable(node) -> (x, y), e.g. a random-point
        #                  sampler -- called with THIS node so it can see the
        #                  live obstacle link. The initial goal is resolved
        #                  further down, after obstacle_pose connects, not
        #                  here -- goal_fn's first call needs it to exist.
        #   waypoints   -- fixed list, cycled in order
        self.goal_fn = goal_fn
        self.waypoints = list(waypoints) if waypoints else None
        self.patrol = patrol
        self.waypoint_idx = 0

        # Hard ROOM-FRAME safety bound, independent of the arena-in-
        # distribution check below: that check only fires once the robot has
        # ALREADY left the 5x5 trained box, which can be a couple of metres
        # from any intended play area -- observed in sim to let the robot
        # drift 2-3 m off course before holding. This one is a physical
        # perimeter around the actual demo area; it trips first and holds
        # before the robot gets that far. (x_min, x_max, y_min, y_max) or None
        # to disable (matches prior behavior for a single fixed-goal run).
        self.room_bounds = room_bounds

        self.goal_x = goal_x
        self.goal_y = goal_y

        self.get_logger().info('Loading PPO policy and PNCBF ...')
        self.policy = load_policy()

        model = VNet()
        model.load_state_dict(torch.load(VNET_PATH, map_location='cpu',
                                         weights_only=True))
        model.eval()
        self.model = model

        # Branch A's box pins v to the WALKABLE range; DeadbandCBFFilter adds
        # the v=0 branch, since {0} U [MIN_SPEED, MAX_SPEED] is not convex.
        walk = OSQPFilter(
            model,
            u_low=[MIN_SPEED, -MAX_YAW_SPEED],
            u_high=[MAX_SPEED, MAX_YAW_SPEED],
            alpha_gain=CBF_ALPHA_GAIN,
            rho=CBF_RHO,
        )
        self.filter = DeadbandCBFFilter(walk, MIN_SPEED, MAX_SPEED,
                                        MAX_YAW_SPEED, min_yaw=MIN_YAW_SPEED)

        # Warm up torch autograd and the OSQP factorization OFF the control
        # loop -- the first solve is far slower than steady state and a 10 Hz
        # tick has no room for it.
        t0 = time.time()
        walk.set_goal((3.5, 0.6))
        self.filter(np.array([1.0, 1.0, 0.0]), np.array([0.5, 0.0]))
        self.get_logger().info(f'Filter warmup {1e3 * (time.time() - t0):.0f} ms')

        self.pose_source = PoseSource()
        self.pose_source.connect()
        time.sleep(0.5)
        self.pose_source.calibrate(known_room_frame_heading_rad=0.0,
                                   current_imu_yaw_rad=0.0)

        self.obstacle_pose = CrazyflieLighthousePose(
            OBSTACLE_CRAZYFLIE_URI, log_period_ms=50)
        self.obstacle_pose.connect()
        time.sleep(0.5)  # let the first obstacle pose sample arrive

        # Resolve the initial goal now that obstacle_pose is live, so a
        # goal_fn sampler can reject-sample against a real obstacle fix
        # instead of guessing blind on the very first call.
        if self.goal_fn is not None:
            self.goal_x, self.goal_y = self.goal_fn(self)
        elif self.waypoints:
            self.goal_x, self.goal_y = self.waypoints[0]

        self.arrived_ticks = 0
        self.solve_ms_max = 0.0
        self._goal_set_time = time.monotonic()

        self.cmd_pub = self.create_publisher(TwistStamped, '/cmd_vel', 10)
        self.timer = self.create_timer(1.0 / RATE_HZ, self.control_loop)
        self._log_target(f'with alpha={CBF_ALPHA_GAIN}')

    def _log_target(self, suffix=''):
        msg = f'>>> TARGET ({self.goal_x:+.2f}, {self.goal_y:+.2f}) <<<'
        if suffix:
            msg += f'  {suffix}'
        self.get_logger().info(msg)

    def publish(self, vx, wz):
        msg = TwistStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'base_link'
        msg.twist.linear.x = float(vx)
        msg.twist.angular.z = float(wz)
        self.cmd_pub.publish(msg)

    def _advance_patrol_goal(self):
        if self.goal_fn is not None:
            self.goal_x, self.goal_y = self.goal_fn(self)
        else:
            self.waypoint_idx = (self.waypoint_idx + 1) % len(self.waypoints)
            self.goal_x, self.goal_y = self.waypoints[self.waypoint_idx]
        self.arrived_ticks = 0
        self._goal_set_time = time.monotonic()

    def control_loop(self):
        try:
            x, y, yaw = self.pose_source.get_pose()
        except Exception as e:  # noqa: BLE001
            self.get_logger().error(f'Pose read failed: {e}')
            return
        if self.pose_source.pose_age_s() > ROBOT_POSE_MAX_AGE_S:
            self.get_logger().error('Robot pose stale -- holding.',
                                    throttle_duration_sec=2.0)
            self.publish(0.0, 0.0)
            return
        if self.obstacle_pose.pose_age_s() > OBSTACLE_POSE_MAX_AGE_S:
            self.get_logger().error('Obstacle pose stale -- holding.',
                                    throttle_duration_sec=2.0)
            self.publish(0.0, 0.0)
            return
        if self.room_bounds is not None:
            x_min, x_max, y_min, y_max = self.room_bounds
            if not (x_min <= x <= x_max and y_min <= y <= y_max):
                self.get_logger().error(
                    f'Robot at ({x:.2f}, {y:.2f}) is outside the safe room '
                    f'bound [{x_min:.1f},{x_max:.1f}] x [{y_min:.1f},{y_max:.1f}] '
                    f'-- holding. Will not recover on its own; check the robot.',
                    throttle_duration_sec=2.0)
                self.publish(0.0, 0.0)
                return

        patrolling = self.patrol and (self.goal_fn is not None or self.waypoints)

        dist = math.hypot(self.goal_x - x, self.goal_y - y)
        if dist < GOAL_TOL_M:
            self.arrived_ticks += 1
            if self.arrived_ticks >= ARRIVE_TICKS:
                self.get_logger().info(
                    f'Arrived at ({x:.2f}, {y:.2f}), dist {dist:.2f} m. '
                    f'Max QP solve {self.solve_ms_max:.1f} ms.')
                if patrolling:
                    self._advance_patrol_goal()
                    self._log_target()
                    return
                self.timer.cancel()
                raise SystemExit
            return
        self.arrived_ticks = 0

        if (patrolling and
                time.monotonic() - self._goal_set_time > PATROL_STALL_TIMEOUT_S):
            self.get_logger().warn(
                f'Goal ({self.goal_x:.2f}, {self.goal_y:.2f}) not reached '
                f'after {PATROL_STALL_TIMEOUT_S:.0f} s -- picking a new one.')
            self._advance_patrol_goal()
            self._log_target()
            return

        # --- 2. room -> arena ------------------------------------------------
        ox, oy = self.obstacle_pose.get_xy()
        tf = ArenaTransform((ox, oy))
        ax, ay = tf.to_arena(x, y)
        gx, gy = tf.to_arena(self.goal_x, self.goal_y)
        heading = yaw + MOUNT_YAW_OFFSET_RAD

        if not tf.in_distribution(ax, ay):
            # Outside the 5x5 box V was trained on. The network will still
            # return a number; it just does not mean anything. Refuse rather
            # than act on an extrapolated barrier.
            self.get_logger().error(
                f'Robot at arena ({ax:.2f}, {ay:.2f}) is outside the trained '
                f'{ARENA_SIZE:.0f}x{ARENA_SIZE:.0f} box -- V is extrapolating, '
                f'holding. (Robot is >{ARENA_SIZE / 2:.1f} m from the obstacle.)',
                throttle_duration_sec=2.0)
            self.publish(0.0, 0.0)
            return

        goal_drift = math.hypot(gx - TRAINED_GOAL[0], gy - TRAINED_GOAL[1])
        if goal_drift > GOAL_DRIFT_WARN_M:
            self.get_logger().warn(
                f'Goal maps to arena ({gx:.2f}, {gy:.2f}), {goal_drift:.2f} m '
                f'from the goal V was trained for '
                f'({TRAINED_GOAL[0]:.2f}, {TRAINED_GOAL[1]:.2f}). '
                f'pi generalizes, V does not -- the barrier is off-distribution.',
                throttle_duration_sec=5.0)

        # Gate the RL policy behind a simple turn-in-place, like the
        # analytic controller's ALIGN state, instead of calling it at any
        # heading error. Observed in sim: the frozen policy does wide curved
        # loops (not turn-then-go) when the goal is behind/to the side of
        # the current heading -- roughly 1 m off-path before straightening
        # out, enough to blow through a small demo box's safety margin. This
        # bounds the heading error the policy ever sees to the gentler,
        # mostly-straight regime it handles well.
        bearing = math.atan2(gy - ay, gx - ax)
        heading_err = (bearing - heading + math.pi) % (2 * math.pi) - math.pi
        if abs(heading_err) > PNCBF_ALIGN_TOL_RAD:
            wz = clamp_with_floor(PNCBF_ALIGN_KP * heading_err,
                                  MIN_YAW_SPEED, MAX_YAW_SPEED)
            self.get_logger().info(
                f'ALIGN err {math.degrees(heading_err):+.1f} deg -> wz {wz:+.2f}',
                throttle_duration_sec=1.0)
            self.publish(0.0, wz)
            return

        x_arena = np.array([ax, ay, heading], dtype=np.float64)
        # V is goal-conditioned; the barrier must know the goal we are driving
        # to, or it certifies against a trajectory that will never happen.
        self.filter.walk.set_goal((gx, gy))

        # --- 3+4. RL policy proposes the velocity ---------------------------
        obs = get_obs(x_arena[None, :], goal=np.array([gx, gy]))
        u_nom, _ = self.policy.predict(obs.astype(np.float32), deterministic=True)
        u_nom = np.asarray(u_nom, dtype=np.float64).reshape(2)
        # The policy's action space is the TRAINING box (+/-1, +/-pi); clip to
        # the robot's before filtering so the QP's reference point is feasible.
        v_low = -MAX_SPEED if ALLOW_REVERSE else 0.0
        u_nom = np.clip(u_nom, [v_low, -MAX_YAW_SPEED], [MAX_SPEED, MAX_YAW_SPEED])

        # --- 5. CBF filters it ----------------------------------------------
        t0 = time.time()
        u_safe, info = self.filter(x_arena, u_nom)
        solve_ms = 1e3 * (time.time() - t0)
        self.solve_ms_max = max(self.solve_ms_max, solve_ms)

        v, omega = float(u_safe[0]), float(u_safe[1])

        if info['delta'] > 1e-6:
            # Slack active: the QP could not honour the barrier within the
            # robot's input limits. Not necessarily a collision, but it is the
            # filter telling you it is out of authority.
            self.get_logger().error(
                f'CBF INFEASIBLE (delta={info["delta"]:.3f}, B={info["B"]:+.3f}) '
                f'-- input limits insufficient here.',
                throttle_duration_sec=0.5)

        self.get_logger().info(
            f'B {info["B"]:+.3f} {"[ell]" if info["used_ell"] else "[V]"} | '
            f'u_nom ({u_nom[0]:+.2f}, {u_nom[1]:+.2f}) -> '
            f'u_safe ({v:+.2f}, {omega:+.2f}) | '
            f'intervention {info["intervention"]:.3f} | {solve_ms:.1f} ms',
            throttle_duration_sec=1.0)

        # --- 6. publish ------------------------------------------------------
        self.publish(v, omega)


def main():
    if len(sys.argv) < 3:
        print('Usage: python3 g1_pncbf_controller.py <goal_x> <goal_y>')
        return
    rclpy.init()
    node = G1PNCBFAutopilot(float(sys.argv[1]), float(sys.argv[2]))
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, SystemExit):
        pass
    finally:
        node.pose_source.close()
        node.obstacle_pose.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
