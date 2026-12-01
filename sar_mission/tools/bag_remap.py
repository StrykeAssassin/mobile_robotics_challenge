#!/usr/bin/env python3
"""Rebuild the live map from a recorded bag, with and without the tracking guard. Laptop, no ROS.

    python3 tools/bag_remap.py ~/bags/mapping_run_1201_152507 --out remap.png
    python3 tools/bag_remap.py <bag> --start-corner NW --out remap.png   # court outline for that start

Uses /zed/zed_node/odom, /zed/zed_node/imu/data and /sar/scan (all in our mapping and mission bags).
Left: the map as the car built it (raw ZED odometry). Right: the same scans placed with the guarded
odometry (core/tracking_check.OdomGuard: ZED jumps replaced by gyro dead reckoning, scans skipped
while tracking is bad). It also lists every jump the check found.
--no-fake: drop beams at exactly unknown_range (1.2 m): the fake 'no depth' obstacles of the old
missing-depth check, to see the map without them.
"""
import argparse
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..'))

from bagread import Bag  # noqa: E402
from sar_mission.core.geometry import Pose2D, start_pose_from_corner  # noqa: E402
from sar_mission.core.grid import LiveGrid  # noqa: E402
from sar_mission.core.scan_utils import Scan  # noqa: E402
from sar_mission.core.tracking_check import OdomGuard, TrackingCheck  # noqa: E402


def interp_pose(T, P, t):
    i = int(np.searchsorted(T, t))
    if i <= 0:
        return P[0]
    if i >= len(T):
        return P[-1]
    a, b = P[i - 1], P[i]
    f = (t - T[i - 1]) / max(T[i] - T[i - 1], 1e-9)
    dyaw = math.atan2(math.sin(b.yaw - a.yaw), math.cos(b.yaw - a.yaw))
    return Pose2D(a.x + f * (b.x - a.x), a.y + f * (b.y - a.y), a.yaw + f * dyaw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('bag')
    ap.add_argument('--out', default='remap.png')
    ap.add_argument('--start-corner', default='SW')
    ap.add_argument('--arena', type=float, nargs=2, default=[9.72, 6.38])
    ap.add_argument('--inset', type=float, default=0.75)
    ap.add_argument('--sensor-offset', type=float, default=0.2)
    ap.add_argument('--open-range', type=float, default=3.0)
    ap.add_argument('--no-fake', action='store_true')
    ap.add_argument('--unknown-range', type=float, default=1.2)
    a = ap.parse_args()

    bag = Bag(a.bag)
    od = [m for _, m in bag.read('/zed/zed_node/odom')]
    im = [m for _, m in bag.read('/zed/zed_node/imu/data')]
    sc = [m for _, m in bag.read('/sar/scan')]
    if not od or not sc:
        sys.exit('need /zed/zed_node/odom and /sar/scan in the bag')
    t0 = od[0].stamp
    guard = OdomGuard(Pose2D, TrackingCheck())
    # feed IMU and odometry in time order
    events = sorted([(m.stamp, 0, m) for m in im] + [(m.stamp, 1, m) for m in od], key=lambda e: e[:2])
    T, RAW, GRD, OK = [], [], [], []
    jumps = []
    for t, kind, m in events:
        if kind == 0:
            guard.add_gyro(t, m.gyro[2])
            continue
        raw = Pose2D(m.x, m.y, m.yaw)
        n0 = guard.n_jumps
        g = guard.update(t, raw, m.z)
        if guard.n_jumps > n0:
            jumps.append((t - t0, guard.check.last_reason))
        T.append(t)
        RAW.append(raw)
        GRD.append(g)
        OK.append(not guard.bad)
    T = np.array(T)
    OK = np.array(OK)
    print('%d odometry messages, %d IMU, %d scans, %.0f s' % (len(od), len(im), len(sc), T[-1] - t0))
    print('tracking jumps found: %d' % len(jumps))
    for tj, why in jumps:
        print('  %6.1f s  %s' % (tj, why))
    end_raw, end_g = RAW[-1], GRD[-1]
    print('final pose raw (%.2f, %.2f, %.0f deg)  guarded (%.2f, %.2f, %.0f deg)'
          % (end_raw.x, end_raw.y, math.degrees(end_raw.yaw), end_g.x, end_g.y, math.degrees(end_g.yaw)))

    grids = []
    n_fake = 0
    for use_guard in (False, True):
        grid = LiveGrid(-15.0, -15.0, 30.0, 0.1, open_range=a.open_range)
        last = -1e9
        for m in sc:
            t = m.stamp
            if t - last < 0.18 or t < T[0] or t > T[-1]:
                continue
            i = min(int(np.searchsorted(T, t)), len(T) - 1)
            if use_guard and not OK[i]:
                continue
            last = t
            p = interp_pose(T, GRD if use_guard else RAW, t)
            sp = Pose2D(p.x + a.sensor_offset * math.cos(p.yaw), p.y + a.sensor_offset * math.sin(p.yaw), p.yaw)
            r = m.ranges.astype(float).copy()
            if a.no_fake:
                fake = np.isclose(r, a.unknown_range, atol=1e-3)
                n_fake += int(fake.sum()) if use_guard else 0
                r[fake] = np.nan
            s = Scan(r, m.angle_min, m.angle_increment, m.range_min, m.range_max)
            grid.update(sp, s, 5.0)
        grids.append(grid)
    if a.no_fake:
        print('fake 1.2 m beams dropped: %d' % n_fake)

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon
    start = start_pose_from_corner(a.start_corner, a.arena, a.inset, 'edge')
    corners = [(0, 0), (a.arena[0], 0), (a.arena[0], a.arena[1]), (0, a.arena[1])]
    outline = [start.inverse_apply(x, y) for x, y in corners]        # court in the start (odom) frame
    fig, axs = plt.subplots(1, 2, figsize=(14, 7))
    for ax, grid, poses, title in ((axs[0], grids[0], RAW, 'raw ZED odometry (as the car mapped)'),
                                   (axs[1], grids[1], GRD, 'guarded odometry (jumps removed)')):
        img = np.full(grid.L.shape, 0.8)
        img[grid.L < -0.05] = 1.0
        img[grid.L > grid.occ_threshold] = 0.0
        ext = (grid.ox, grid.ox + grid.n * grid.res, grid.oy, grid.oy + grid.n * grid.res)
        ax.imshow(img, cmap='gray', vmin=0, vmax=1, origin='lower', extent=ext)
        ax.add_patch(Polygon(outline, closed=True, fill=False, ec='r', lw=1.5))
        ax.plot([p.x for p in poses[::5]], [p.y for p in poses[::5]], 'b-', lw=0.6)
        ax.plot(0, 0, 'b>', ms=9)
        known = np.argwhere(grid.L != 0)
        if len(known):
            r0, c0 = known.min(axis=0)
            r1, c1 = known.max(axis=0)
            ax.set_xlim(grid.ox + c0 * grid.res - 1, grid.ox + c1 * grid.res + 1)
            ax.set_ylim(grid.oy + r0 * grid.res - 1, grid.oy + r1 * grid.res + 1)
        ax.set_aspect('equal')
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.3)
    fig.suptitle('%s: %d tracking jumps; red = court if the car started %s' %
                 (os.path.basename(a.bag.rstrip('/')), len(jumps), a.start_corner))
    fig.tight_layout()
    fig.savefig(a.out, dpi=110)
    print('wrote %s' % a.out)


if __name__ == '__main__':
    main()
