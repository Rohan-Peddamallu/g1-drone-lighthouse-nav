#!/usr/bin/env python3
"""Plot a real hardware run logged by g1_desktop_controller.py's --log_csv
option, in the same style as simulate_obstacle_avoidance.py's figures, so it
can sit next to the sim panels in a paper.

Usage:
    python3 g1_desktop_controller.py <goal_x> <goal_y> run.csv   # on hardware
    python3 plot_hardware_run.py run.csv --png hardware_run.png
"""
import argparse
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

OBSTACLE_RADIUS_M = 0.203
ROBOT_RADIUS_M = 0.25
COLLISION_DIST_M = OBSTACLE_RADIUS_M + ROBOT_RADIUS_M
SAFE_DIST_M = COLLISION_DIST_M + 0.10
OBSTACLE_SAFETY_M = SAFE_DIST_M + 0.45

STATE_COLOR = {'ALIGN': 'tab:blue', 'MARCH': 'tab:green', 'HOLD': 'tab:red'}


def load(path):
    rows = []
    with open(path) as f:
        for row in csv.DictReader(f):
            rows.append({
                't': float(row['t']),
                'x': float(row['x']),
                'y': float(row['y']),
                'ox': float(row['obstacle_x']),
                'oy': float(row['obstacle_y']),
                'state': row['state'],
            })
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('csv_path')
    ap.add_argument('--png', default='hardware_run.png')
    ap.add_argument('--goal', nargs=2, type=float, metavar=('X', 'Y'))
    args = ap.parse_args()

    rows = load(args.csv_path)
    x = [r['x'] for r in rows]
    y = [r['y'] for r in rows]

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.set_title('G1 obstacle avoidance -- hardware run', fontsize=12, fontweight='bold')

    # Obstacle: use its mean logged position (it may drift slightly during
    # the run from pose noise, but should be roughly stationary or its own
    # tracked path if it moved).
    ox = [r['ox'] for r in rows if r['ox'] == r['ox']]  # drop NaN
    oy = [r['oy'] for r in rows if r['oy'] == r['oy']]
    if ox:
        obs_x, obs_y = sum(ox) / len(ox), sum(oy) / len(oy)
        for radius, alpha in ((OBSTACLE_SAFETY_M, 0.10), (SAFE_DIST_M, 0.18),
                              (COLLISION_DIST_M, 0.35)):
            ax.add_patch(Circle((obs_x, obs_y), radius, color='tab:orange',
                                 alpha=alpha, linewidth=0))
        ax.add_patch(Circle((obs_x, obs_y), OBSTACLE_RADIUS_M,
                             color='tab:orange', alpha=0.9, linewidth=0))

    # Path, colored by control state.
    for i in range(1, len(rows)):
        color = STATE_COLOR.get(rows[i]['state'], 'gray')
        ax.plot(x[i - 1:i + 1], y[i - 1:i + 1], color=color, linewidth=2)

    ax.plot(x[0], y[0], 'o', color='black', markersize=8, label='start')
    if args.goal:
        ax.plot(args.goal[0], args.goal[1], '*', color='mediumvioletred',
                markersize=20, label='goal', zorder=5)

    ax.set_xlabel('X (m)')
    ax.set_ylabel('Y (m)')
    ax.set_aspect('equal', adjustable='datalim')
    ax.grid(alpha=0.3)

    handles = [plt.Line2D([0], [0], color=c, lw=2, label=s)
               for s, c in STATE_COLOR.items()]
    ax.legend(handles=handles + ax.get_legend_handles_labels()[0],
              loc='best', fontsize=8)

    fig.tight_layout()
    fig.savefig(args.png, dpi=200)
    print(f'Wrote {args.png}')


if __name__ == '__main__':
    main()
