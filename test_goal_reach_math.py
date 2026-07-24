"""
test_goal_reach_math.py

Pure-math unit tests for g1_goal_reach.py's control law -- no hardware,
no network, safe to run anywhere.

Usage:
    python3 test_goal_reach_math.py
"""
import math

from g1_goal_reach import (
    compute_velocity_command,
    _wrap_angle,
    GOAL_TOLERANCE_M,
    MAX_LINEAR_SPEED,
    MAX_YAW_SPEED,
)

failures = []


def check(name, condition, detail=""):
    status = "PASS" if condition else "FAIL"
    print(f"[{status}] {name}" + (f" -- {detail}" if detail and not condition else ""))
    if not condition:
        failures.append(name)


def approx(a, b, tol=1e-6):
    return abs(a - b) <= tol


# --- _wrap_angle ---
check("wrap_angle(0) == 0", approx(_wrap_angle(0.0), 0.0))
check("wrap_angle(pi) == pi (boundary)", approx(abs(_wrap_angle(math.pi)), math.pi))
check("wrap_angle(3*pi/2) wraps to -pi/2",
      approx(_wrap_angle(3 * math.pi / 2), -math.pi / 2),
      detail=f"got {_wrap_angle(3 * math.pi / 2):.4f}")
check("wrap_angle(-3*pi/2) wraps to pi/2",
      approx(_wrap_angle(-3 * math.pi / 2), math.pi / 2),
      detail=f"got {_wrap_angle(-3 * math.pi / 2):.4f}")
check("wrap_angle(4*pi) == 0 (multi-wrap)", approx(_wrap_angle(4 * math.pi), 0.0, tol=1e-6))

# --- compute_velocity_command: at goal ---
vx, vy, vyaw, dist = compute_velocity_command(0.0, 0.0, 0.0, 0.0, 0.0)
check("at goal exactly -> zero cmd", (vx, vy, vyaw) == (0.0, 0.0, 0.0), detail=f"got {(vx, vy, vyaw)}")

vx, vy, vyaw, dist = compute_velocity_command(0.0, 0.0, 0.0, 0.05, 0.0)
check("inside tolerance -> zero cmd",
      (vx, vy, vyaw) == (0.0, 0.0, 0.0) and dist < GOAL_TOLERANCE_M,
      detail=f"dist={dist:.3f} cmd={(vx, vy, vyaw)}")

# --- straight ahead, robot facing goal (yaw=0), goal on +x axis ---
vx, vy, vyaw, dist = compute_velocity_command(0.0, 0.0, 0.0, 1.0, 0.0)
check("facing goal directly -> vx>0, vy~0, vyaw~0",
      vx > 0 and approx(vy, 0.0, 1e-3) and approx(vyaw, 0.0, 1e-3),
      detail=f"got vx={vx:.3f} vy={vy:.3f} vyaw={vyaw:.3f}")

# --- goal directly behind (yaw=0, goal on -x axis): should turn, not strafe backwards blindly ---
vx, vy, vyaw, dist = compute_velocity_command(0.0, 0.0, 0.0, -1.0, 0.0)
check("goal behind -> nonzero vyaw to turn toward it",
      abs(vyaw) > 0.01, detail=f"got vyaw={vyaw:.3f}")

# --- goal to the left (yaw=0, goal on +y axis): body-frame vy should be positive ---
vx, vy, vyaw, dist = compute_velocity_command(0.0, 0.0, 0.0, 0.0, 1.0)
check("goal to the left -> body vy > 0",
      vy > 0, detail=f"got vx={vx:.3f} vy={vy:.3f} vyaw={vyaw:.3f}")

# --- rotated robot: yaw=90deg (facing +y), goal on +x axis (world) should read as "behind-right" in body frame ---
vx, vy, vyaw, dist = compute_velocity_command(0.0, 0.0, math.pi / 2, 1.0, 0.0)
check("yaw=90deg, world +x goal -> body vy < 0 (goal is to robot's right)",
      vy < 0, detail=f"got vx={vx:.3f} vy={vy:.3f} vyaw={vyaw:.3f}")

# --- saturation: a far-away goal must clamp to MAX_LINEAR_SPEED / MAX_YAW_SPEED ---
vx, vy, vyaw, dist = compute_velocity_command(0.0, 0.0, 0.0, 100.0, 100.0)
speed = math.hypot(vx, vy)
check("far goal -> linear speed clamped to MAX_LINEAR_SPEED",
      speed <= MAX_LINEAR_SPEED + 1e-6, detail=f"got speed={speed:.3f} (limit {MAX_LINEAR_SPEED})")
check("far goal -> |vyaw| clamped to MAX_YAW_SPEED",
      abs(vyaw) <= MAX_YAW_SPEED + 1e-6, detail=f"got vyaw={vyaw:.3f} (limit {MAX_YAW_SPEED})")

# --- symmetry: mirrored goal about robot heading should mirror vy, keep vx/vyaw magnitude ---
vx1, vy1, vyaw1, _ = compute_velocity_command(0.0, 0.0, 0.0, 1.0, 0.5)
vx2, vy2, vyaw2, _ = compute_velocity_command(0.0, 0.0, 0.0, 1.0, -0.5)
check("mirrored goal (y -> -y) mirrors body vy and vyaw",
      approx(vx1, vx2, 1e-6) and approx(vy1, -vy2, 1e-6) and approx(vyaw1, -vyaw2, 1e-6),
      detail=f"({vx1:.3f},{vy1:.3f},{vyaw1:.3f}) vs ({vx2:.3f},{vy2:.3f},{vyaw2:.3f})")

print()
if failures:
    print(f"{len(failures)} check(s) FAILED: {failures}")
    raise SystemExit(1)
else:
    print("All checks passed.")
