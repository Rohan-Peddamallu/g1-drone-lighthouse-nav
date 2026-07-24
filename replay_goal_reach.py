"""
replay_goal_reach.py

Feeds the recorded pose_track.csv through g1_goal_reach's
compute_velocity_command() as if it were a live control loop -- no robot,
no network, no drone. Lets you sanity-check the control law's behavior
(smoothness, saturation, oscillation near the goal) against real recorded
motion before ever running it live.

Usage:
    python3 replay_goal_reach.py <goal_x> <goal_y> [csv_path]
"""
import csv
import math
import sys

from g1_goal_reach import (
    compute_velocity_command,
    GOAL_TOLERANCE_M,
    MAX_LINEAR_SPEED,
    MAX_YAW_SPEED,
)


def load(path):
    rows = []
    with open(path) as f:
        for row in csv.DictReader(f):
            rows.append((
                float(row["t"]),
                float(row["x"]),
                float(row["y"]),
                math.radians(float(row["fused_yaw_deg"])),
            ))
    return rows


def main():
    if len(sys.argv) < 3:
        print(f"Usage: python3 {sys.argv[0]} <goal_x> <goal_y> [csv_path]")
        sys.exit(1)

    goal_x = float(sys.argv[1])
    goal_y = float(sys.argv[2])
    csv_path = sys.argv[3] if len(sys.argv) > 3 else "pose_track.csv"

    rows = load(csv_path)
    print(f"Replaying {len(rows)} samples from {csv_path} toward goal ({goal_x}, {goal_y})\n")

    results = []
    for t, x, y, yaw in rows:
        vx, vy, vyaw, dist = compute_velocity_command(x, y, yaw, goal_x, goal_y)
        speed = math.hypot(vx, vy)
        results.append((t, x, y, yaw, vx, vy, vyaw, dist, speed))

    # --- diagnostics ---
    max_speed = max(r[8] for r in results)
    max_vyaw = max(abs(r[6]) for r in results)
    reached = [r for r in results if r[7] < GOAL_TOLERANCE_M]
    over_linear = [r for r in results if r[8] > MAX_LINEAR_SPEED + 1e-6]
    over_yaw = [r for r in results if abs(r[6]) > MAX_YAW_SPEED + 1e-6]

    # biggest frame-to-frame command jump (a proxy for "would this feel jerky on hardware")
    max_jump = 0.0
    max_jump_t = None
    for a, b in zip(results, results[1:]):
        jump = math.hypot(b[4] - a[4], b[5] - a[5])
        if jump > max_jump:
            max_jump, max_jump_t = jump, b[0]

    print(f"samples                 : {len(results)}")
    print(f"distance range           : {min(r[7] for r in results):.3f} m .. {max(r[7] for r in results):.3f} m")
    print(f"max combined linear speed: {max_speed:.3f} m/s (limit {MAX_LINEAR_SPEED})")
    print(f"max |vyaw|               : {max_vyaw:.3f} rad/s (limit {MAX_YAW_SPEED})")
    print(f"samples over linear limit: {len(over_linear)} / {len(results)}")
    print(f"samples over yaw limit   : {len(over_yaw)} / {len(results)}")
    print(f"largest frame-to-frame vx/vy jump: {max_jump:.3f} m/s at t={max_jump_t}")
    print(f"samples within goal tolerance ({GOAL_TOLERANCE_M} m): {len(reached)} / {len(results)}")

    if over_linear:
        worst = max(over_linear, key=lambda r: r[8])
        print(f"\n[FLAG] combined linear speed exceeded {MAX_LINEAR_SPEED} m/s at t={worst[0]:.2f}s "
              f"(speed={worst[8]:.3f}) -- known bug: vx/vy are clamped independently, not as a vector.")

    print("\nfirst 5 rows (t, x, y, yaw_deg, vx, vy, vyaw, dist):")
    for r in results[:5]:
        t, x, y, yaw, vx, vy, vyaw, dist, speed = r
        print(f"  t={t:6.2f} pose=({x:+.3f},{y:+.3f},{math.degrees(yaw):+6.1f}deg) "
              f"cmd=(vx={vx:+.3f},vy={vy:+.3f},vyaw={vyaw:+.3f}) dist={dist:.3f}")

    print("\nlast 5 rows:")
    for r in results[-5:]:
        t, x, y, yaw, vx, vy, vyaw, dist, speed = r
        print(f"  t={t:6.2f} pose=({x:+.3f},{y:+.3f},{math.degrees(yaw):+6.1f}deg) "
              f"cmd=(vx={vx:+.3f},vy={vy:+.3f},vyaw={vyaw:+.3f}) dist={dist:.3f}")


if __name__ == "__main__":
    main()
