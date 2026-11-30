#!/usr/bin/env python3
"""Text-only check of /sar/scan and /sar/floor (no rviz needed; works on Foxy, best-effort QoS).

depth_scan running (car.launch.py mission:=false detector:=false), then:
    python3 tools/scan_check.py --empty       # 3 m+ of empty floor in front: expect PASS
    python3 tools/scan_check.py --box 1.0     # a box 1.0 m in front of the lens: expect PASS
"""
import argparse
import json
import sys
import time

import numpy as np
import rclpy
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--secs', type=float, default=4.0)
    ap.add_argument('--empty', action='store_true', help='expect nothing within 3 m, +-30 deg')
    ap.add_argument('--box', type=float, default=None, help='expected distance (m) of a box straight ahead')
    ap.add_argument('--unknown-range', type=float, default=1.2, help='depth_scan unknown_range')
    a = ap.parse_args()

    rclpy.init()
    node = rclpy.create_node('scan_check')
    scans, floor = [], [None]
    meta = {}

    def on_scan(m):
        meta['amin'], meta['inc'] = m.angle_min, m.angle_increment
        scans.append(np.array(m.ranges, dtype=float))

    def on_floor(m):
        floor[0] = m.data

    node.create_subscription(LaserScan, '/sar/scan', on_scan, qos_profile_sensor_data)
    node.create_subscription(String, '/sar/floor', on_floor, 10)
    t0 = time.time()
    while time.time() - t0 < a.secs:
        rclpy.spin_once(node, timeout_sec=0.1)
    node.destroy_node()
    rclpy.shutdown()

    if not scans:
        print('no /sar/scan messages in %.0f s: is depth_scan running?' % a.secs)
        return 1
    if floor[0]:
        f = json.loads(floor[0])
        print('floor: mode %s  pitch_deg %.2f  d %.3f  inliers %.2f'
              % (f.get('mode', 'fit (old code)'), f['pitch_deg'], f['d'], f['inliers']))
    r = np.median(np.vstack([s for s in scans if s.size == scans[-1].size]), axis=0)
    ang = np.degrees(meta['amin'] + meta['inc'] * np.arange(r.size))
    fin = np.isfinite(r)
    holes = fin & (np.abs(r - a.unknown_range) < 0.005)
    real = fin & ~holes
    print('%d scans (%.1f Hz), %d beams %.0f..%.0f deg, median per beam'
          % (len(scans), len(scans) / a.secs, r.size, ang[0], ang[-1]))
    print('beams  0-1 m: %d   1-2 m: %d   2-3 m: %d   3+ m: %d   none: %d   (missing-depth beams at %.1f m: %d)'
          % (np.sum(real & (r < 1)), np.sum(real & (r >= 1) & (r < 2)), np.sum(real & (r >= 2) & (r < 3)),
             np.sum(real & (r >= 3)), np.sum(~fin), a.unknown_range, np.sum(holes)))
    ahead = np.abs(ang) <= 15.0
    ra = np.where(fin & ahead, r, np.inf)
    i = int(np.argmin(np.where(fin, r, np.inf)))
    print('straight ahead (+-15 deg) closest: %s   nearest overall: %s at %+.0f deg'
          % ('%.2f m' % ra.min() if np.isfinite(ra.min()) else 'none',
             '%.2f m' % r[i] if fin[i] else 'none', ang[i]))
    ok = True
    if a.empty:
        bad = fin & (np.abs(ang) <= 30.0) & (r < 3.0)
        ok = not bad.any()
        print('EMPTY FLOOR: %s (%d beams within 3 m, +-30 deg; %d of them missing-depth)'
              % ('PASS' if ok else 'FAIL', np.sum(bad), np.sum(bad & holes)))
    if a.box is not None:
        hit = fin & ahead & (np.abs(r - a.box) < 0.15)
        near = fin & ahead & (r < a.box - 0.15)
        ok = hit.any() and not near.any()
        print('BOX at %.2f m: %s (%d beams at %.2f+-0.15 m, %d beams closer)'
              % (a.box, 'PASS' if ok else 'FAIL', np.sum(hit), a.box, np.sum(near)))
    return 0 if ok else 2


if __name__ == '__main__':
    sys.exit(main())
