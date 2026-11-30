#!/usr/bin/env python3
"""What did the car actually do? A quick report from a mapping or mission rosbag.

Run it on the laptop, not the car (needs Python 3.8+ and `pip install rosbags numpy`; add
matplotlib for --plot):

    python3 tools/bag_report.py ~/Desktop/robotics/session_1130/bags/mapping_run_1130_1633
    python3 tools/bag_report.py <bag folder> --plot run.png

It prints:
  * the status timeline (auto mapper or local driver), and how long the car was blocked/reversing;
  * the car's response to /cmd_vel, from odometry: delay from a go command to moving, top speed,
    and how far it rolls after a stop command;
  * whether reverse commands really moved the car backwards;
  * distance driven and where the car ended.
This is how the 30 Nov runs were analysed (Group8_NextPhase_Plan.md).
"""
import argparse
import math
from pathlib import Path

import numpy as np

STATUS_TOPICS = ('/sar/mapper_status', '/sar/driver_status')


def read(bag, topics):
    from rosbags.highlevel import AnyReader
    from rosbags.typesys import Stores, get_typestore
    out = dict((t, []) for t in topics)
    with AnyReader([Path(bag)], default_typestore=get_typestore(Stores.ROS2_FOXY)) as r:
        t0 = r.start_time
        cons = [c for c in r.connections if c.topic in topics]
        for c, ts, raw in r.messages(connections=cons):
            out[c.topic].append(((ts - t0) / 1e9, r.deserialize(raw, c.msgtype)))
    return out


def yaw(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def status_summary(rows):
    """rows: [(t, text)] -> merged spans [(t0, t1, key)] and seconds per key."""
    spans, prev, start = [], None, 0.0
    for t, s in rows:
        key = s.split(' (')[0].split(' t=')[0]
        if key != prev:
            if prev is not None:
                spans.append((start, t, prev))
            prev, start = key, t
    if prev is not None:
        spans.append((start, rows[-1][0], prev))
    per = {}
    for a, b, k in spans:
        per[k] = per.get(k, 0.0) + (b - a)
    return spans, per


def stuck_periods(spans, min_len=15.0):
    """Stretches of blocked/reversing/stuck states (gaps < 3 s merged), longer than min_len."""
    bad = [(a, b) for a, b, k in spans if any(w in k for w in ('blocked', 'reversing', 'stuck', 'last_resort'))]
    merged = []
    for a, b in bad:
        if merged and a - merged[-1][1] < 3.0:
            merged[-1] = (merged[-1][0], b)
        else:
            merged.append((a, b))
    return [(a, b) for a, b in merged if b - a >= min_len]


def response(od, cv):
    """Car response from odometry: go->moving delay, top speed, roll after a stop, reverse effect."""
    T = np.arange(od[0, 0] + 0.3, od[-1, 0], 0.1)

    def pose(t):
        return od[min(np.searchsorted(od[:, 0], t), len(od) - 1)]

    v = []
    for t in T:
        a, b = pose(t - 0.3), pose(t)
        dx, dy = b[1] - a[1], b[2] - a[2]
        v.append((dx * math.cos(b[3]) + dy * math.sin(b[3])) / 0.3)
    v = np.array(v)

    def v_at(t):
        return v[min(np.searchsorted(T, t), len(v) - 1)]

    sign = np.where(cv[:, 1] > 0.05, 1, np.where(cv[:, 1] < -0.05, -1, 0))
    eps, cur = [], None
    for (t, _, _), s in zip(cv, sign):
        if cur is None or s != cur[0]:
            if cur:
                eps.append(cur)
            cur = [s, t, t]
        else:
            cur[2] = t
    if cur:
        eps.append(cur)
    lags, tops, rolls, rev = [], [], [], []
    for s, ta, tb in eps:
        if s == 1 and tb - ta >= 0.5:
            k = np.where((T >= ta) & (T <= tb + 1.5) & (v > 0.1))[0]
            if len(k):
                lags.append(T[k[0]] - ta)
            seg = (T >= ta) & (T <= tb + 1.5)
            if seg.any():
                tops.append(v[seg].max())
            k2 = np.where((T >= tb) & (v < 0.05))[0]
            if len(k2) and v_at(tb) > 0.15:
                a, b = pose(tb), pose(T[k2[0]] + 0.3)
                rolls.append(math.hypot(b[1] - a[1], b[2] - a[2]))
        if s == -1:
            a, b = pose(ta), pose(tb + 0.6)
            dx, dy = b[1] - a[1], b[2] - a[2]
            rev.append(dx * math.cos(a[3]) + dy * math.sin(a[3]))
    return lags, tops, rolls, rev


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('bag')
    ap.add_argument('--plot', default='', help='PNG: final /sar/grid with the car track and stuck spots')
    ap.add_argument('--timeline', action='store_true', help='print every status change')
    a = ap.parse_args()
    topics = ['/zed/zed_node/odom', '/cmd_vel', '/sar/grid'] + list(STATUS_TOPICS)
    d = read(a.bag, topics)
    od = np.array([(t, m.pose.pose.position.x, m.pose.pose.position.y, yaw(m.pose.pose.orientation))
                   for t, m in d['/zed/zed_node/odom']])
    cv = np.array([(t, m.linear.x, m.angular.z) for t, m in d['/cmd_vel']]) if d['/cmd_vel'] else np.zeros((0, 3))
    stopic = next((t for t in STATUS_TOPICS if d[t]), None)
    print('bag %s' % a.bag)
    if len(od) < 2:
        print('no odometry in the bag')
        return 1
    step = np.hypot(np.diff(od[:, 1]), np.diff(od[:, 2]))
    print('odometry %.0f-%.0f s: driven %.1f m, ended at (%.2f, %.2f) heading %.0f deg (start frame)'
          % (od[0, 0], od[-1, 0], step.sum(), od[-1, 1], od[-1, 2], math.degrees(od[-1, 3])))
    jumps = [(round(od[i + 1, 0], 1), round(step[i], 2)) for i in np.where(step > 0.15)[0]]
    if jumps:
        print('odometry jumps > 0.15 m between messages: %s' % jumps[:10])
    spans = []
    if stopic:
        rows = [(t, m.data) for t, m in d[stopic]]
        spans, per = status_summary(rows)
        total = rows[-1][0] - rows[0][0]
        print('\n%s, %.0f s:' % (stopic, total))
        for k, sec in sorted(per.items(), key=lambda kv: -kv[1])[:12]:
            print('  %-34s %6.0f s  %3.0f%%' % (k, sec, 100 * sec / max(total, 1e-6)))
        for i, (t0, t1) in enumerate(stuck_periods(spans), 1):
            p = od[min(np.searchsorted(od[:, 0], t0), len(od) - 1)]
            print('  stuck %d: %.0f-%.0f s (%.0f s) at (%.2f, %.2f) heading %.0f deg'
                  % (i, t0, t1, t1 - t0, p[1], p[2], math.degrees(p[3])))
        if a.timeline:
            for t0, t1, k in spans:
                print('    %7.1f-%7.1f  %s' % (t0, t1, k))
    if len(cv):
        lags, tops, rolls, rev = response(od, cv)
        print('\ncar response to /cmd_vel (from odometry):')
        if lags:
            print('  go -> moving: median %.2f s (%d starts)' % (np.median(lags), len(lags)))
        if tops:
            print('  top speed: median %.2f m/s, max %.2f m/s (commanded linear.x %s)'
                  % (np.median(tops), max(tops), sorted(set(np.round(cv[cv[:, 1] > 0, 1], 2)))))
        if rolls:
            print('  roll after a stop command: median %.2f m, max %.2f m (%d stops)'
                  % (np.median(rolls), max(rolls), len(rolls)))
        if rev:
            back = sum(1 for x in rev if x < -0.05)
            print('  reverse commands: %d, moved the car back > 5 cm: %d (%.0f%%); kept rolling forward > 5 cm: %d'
                  % (len(rev), back, 100.0 * back / len(rev), sum(1 for x in rev if x > 0.05)))
    if a.plot and d['/sar/grid']:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        g = d['/sar/grid'][-1][1]
        w, h, res = g.info.width, g.info.height, g.info.resolution
        ox, oy = g.info.origin.position.x, g.info.origin.position.y
        G = np.array(g.data, dtype=np.int16).reshape(h, w)
        img = np.full((h, w, 3), 0.8)
        img[(G >= 0) & (G < 25)] = (1, 1, 1)
        img[G >= 65] = (0.1, 0.1, 0.1)
        fig, ax = plt.subplots(figsize=(10, 7))
        ax.imshow(img, origin='lower', extent=(ox, ox + w * res, oy, oy + h * res), interpolation='nearest')
        ax.plot(od[:, 1], od[:, 2], '-', color='#1f77b4', lw=2, label='car (odometry)')
        for i, (t0, t1) in enumerate(stuck_periods(spans), 1):
            p = od[min(np.searchsorted(od[:, 0], t0), len(od) - 1)]
            ax.plot(p[1], p[2], 'o', color='#ff7f0e', ms=8)
            ax.annotate('%d: %.0f-%.0f s' % (i, t0, t1), (p[1], p[2]), xytext=(5, 5), textcoords='offset points',
                        color='#ff7f0e', fontsize=9)
        pad = 1.5
        ax.set_xlim(od[:, 1].min() - pad - 1, od[:, 1].max() + pad + 1)
        ax.set_ylim(od[:, 2].min() - pad - 1, od[:, 2].max() + pad + 1)
        ax.set_aspect('equal')
        ax.grid(alpha=0.3)
        ax.legend(loc='upper right', fontsize=8)
        ax.set_title('%s: /sar/grid at the end (black = obstacle, white = free)' % Path(a.bag).name, fontsize=10)
        fig.tight_layout()
        fig.savefig(a.plot, dpi=120)
        print('\nplot: %s' % a.plot)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
