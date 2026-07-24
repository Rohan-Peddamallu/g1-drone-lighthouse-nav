#!/usr/bin/env python3
"""Plot pose_track.csv: XY trajectory, yaw (fused vs IMU), and pose-update latency."""
import csv
import sys

import matplotlib.pyplot as plt

CSV_PATH = sys.argv[1] if len(sys.argv) > 1 else "pose_track.csv"


def load(path):
    t, x, y, fused_yaw, imu_yaw, age = [], [], [], [], [], []
    with open(path) as f:
        for row in csv.DictReader(f):
            t.append(float(row["t"]))
            x.append(float(row["x"]))
            y.append(float(row["y"]))
            fused_yaw.append(float(row["fused_yaw_deg"]))
            imu_yaw.append(float(row["imu_yaw_raw_deg"]))
            age.append(float(row["pose_age_s"]) * 1000.0)  # ms
    return t, x, y, fused_yaw, imu_yaw, age


def break_on_wrap(t, vals, threshold=180.0):
    """Insert NaN gaps where a wrapped angle jumps >threshold, so lines don't
    draw a sawtooth across the +/-180 seam."""
    import math

    out_t, out_v = [t[0]], [vals[0]]
    for i in range(1, len(vals)):
        if abs(vals[i] - vals[i - 1]) > threshold:
            out_t.append(t[i])
            out_v.append(math.nan)
        out_t.append(t[i])
        out_v.append(vals[i])
    return out_t, out_v


def main():
    t, x, y, fused_yaw, imu_yaw, age = load(CSV_PATH)

    fig = plt.figure(figsize=(11, 8), constrained_layout=True)
    gs = fig.add_gridspec(2, 2)
    ax_traj = fig.add_subplot(gs[0, 0])
    ax_age = fig.add_subplot(gs[0, 1])
    ax_yaw = fig.add_subplot(gs[1, :])

    fig.suptitle("Pose track — Lighthouse nav session", fontsize=13, fontweight="bold")

    # --- Trajectory (x, y), colored by time ---
    sc = ax_traj.scatter(x, y, c=t, cmap="viridis", s=6)
    ax_traj.plot(x, y, color="0.7", linewidth=0.5, zorder=0)
    ax_traj.plot(x[0], y[0], "o", color="green", markersize=8, label="start")
    ax_traj.plot(x[-1], y[-1], "o", color="red", markersize=8, label="end")
    ax_traj.set_xlabel("x (m)")
    ax_traj.set_ylabel("y (m)")
    ax_traj.set_title("Trajectory (x, y)")
    ax_traj.set_aspect("equal", adjustable="datalim")
    ax_traj.legend(loc="best", fontsize=8)
    fig.colorbar(sc, ax=ax_traj, label="t (s)", shrink=0.8)

    # --- Pose-update latency over time ---
    ax_age.plot(t, age, color="crimson", linewidth=1)
    ax_age.fill_between(t, age, color="crimson", alpha=0.1)
    ax_age.set_xlabel("time (s)")
    ax_age.set_ylabel("pose_age (ms)")
    ax_age.set_title("Pose-update latency")
    mean_age, max_age = sum(age) / len(age), max(age)
    ax_age.text(
        0.02, 0.95, f"mean {mean_age:.1f} ms · max {max_age:.1f} ms",
        transform=ax_age.transAxes, va="top", fontsize=8, color="0.3",
    )

    # --- Yaw: fused vs IMU raw, over time (break lines at +/-180 wrap) ---
    ft, fv = break_on_wrap(t, fused_yaw)
    it_, iv = break_on_wrap(t, imu_yaw)
    ax_yaw.plot(it_, iv, label="imu_yaw_raw", color="tab:green", linewidth=1)
    ax_yaw.plot(ft, fv, label="fused_yaw (lighthouse-corrected)", color="tab:blue", linewidth=1.2)
    ax_yaw.set_xlabel("time (s)")
    ax_yaw.set_ylabel("yaw (deg)")
    ax_yaw.set_ylim(-180, 180)
    ax_yaw.set_title("Yaw heading — fused vs. raw IMU")
    ax_yaw.legend(loc="upper right", fontsize=8)

    out_path = "pose_track.png"
    fig.savefig(out_path, dpi=150)
    print(f"saved {out_path}")
    plt.show()


if __name__ == "__main__":
    main()
