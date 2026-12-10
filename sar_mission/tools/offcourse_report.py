#!/usr/bin/env python3
"""Off-course tests on the real car (11 Dec), from manual:=true bags. Laptop, no ROS.

    python3 tools/offcourse_report.py loops <bag> [<bag> ...]   # D3: camera drift per loop, per bag
    python3 tools/offcourse_report.py bumps <bag>               # S5: can the IMU tell a bump from braking?
    python3 tools/offcourse_report.py hold  <bag>               # the motor-stop hold (commit 3c3dbde)

loops  Drive a loop by hand and stop with the car back on the taped start mark, still, for >= 3 s; repeat.
       For every stop: how far the camera's raw tracking (/zed/zed_node/odom) puts the car from where it
       was at the first stop (the mark), and the heading difference. One bag per camera profile
       (zed_profile:=default, zed_profile:=quality): smaller numbers = less drift.
bumps  Drive slowly into a cardboard box a few times (throttle held on until the car stops against it),
       and also brake normally and drive over the floor. Contacts are found automatically: the throttle
       stays on (micro_ros_arduino_subscriber) but the car stops within 0.5 s. Compares the IMU's
       horizontal jolt (change of acceleration) at contacts with braking and plain driving, and suggests
       a threshold if they separate.
hold   Park the car (throttle on stop) close to a blank wall for a minute or two. Lists every stop: how
       far /zed/zed_node/odom moved (the camera tracking) and how far /sar/odom moved (what the car
       uses). With the hold working, /sar/odom stays put even when the camera tracking slides.
"""
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from bagread import Bag  # noqa: E402

STOP_THROTTLE = 100        # car_control: throttle 100 = stop (Arduino value = steering*1000 + throttle)


def wrapd(a):
    return (a + 180.0) % 360.0 - 180.0


def odom(b, topic='/zed/zed_node/odom'):
    return np.array([(t, m.x, m.y, math.degrees(m.yaw)) for t, m in b.read(topic)])


def still_periods(o, min_secs=3.0, tol=0.02):
    """[(t0, t1, i_mid)] where the pose moved less than tol m for at least min_secs."""
    out, i0 = [], 0
    for i in range(1, len(o)):
        if math.hypot(o[i, 1] - o[i0, 1], o[i, 2] - o[i0, 2]) > tol:
            if o[i - 1, 0] - o[i0, 0] >= min_secs:
                out.append((o[i0, 0], o[i - 1, 0], (i0 + i - 1) // 2))
            i0 = i
    if o[-1, 0] - o[i0, 0] >= min_secs:
        out.append((o[i0, 0], o[-1, 0], (i0 + len(o) - 1) // 2))
    return out


def loops(paths):
    for p in paths:
        b = Bag(p)
        o = odom(b)
        st = still_periods(o)
        print('== %s: %d stops of >= 3 s' % (os.path.basename(p.rstrip('/')), len(st)))
        if len(st) < 2:
            print('   need at least 2 stops on the mark (the first one is the reference)')
            continue
        ref = o[st[0][2]]
        dist = 0.0
        last = st[0][2]
        errs = []
        for k, (t0, t1, i) in enumerate(st[1:], 1):
            seg = o[last:i + 1]
            dist += float(np.sum(np.hypot(np.diff(seg[:, 1]), np.diff(seg[:, 2]))))
            last = i
            e = math.hypot(o[i, 1] - ref[1], o[i, 2] - ref[2])
            errs.append((e, dist))
            print('   stop %d at %5.0f s: %.2f m and %+5.1f deg from the first stop, after %.0f m driven'
                  % (k, t0 - o[0, 0], e, wrapd(o[i, 3] - ref[3]), dist))
        print('   -> %.1f cm of drift per 10 m driven (last stop)' % (100 * errs[-1][0] / max(errs[-1][1], 1e-6) * 10))
        print('      (only meaningful if every stop was really on the mark; jumps: see hold)')


def bumps(path):
    b = Bag(path)
    im = np.array([(m.stamp, m.accel[0], m.accel[1]) for t, m in b.read('/zed/zed_node/imu/data')])
    o = odom(b)
    ard = [(t, int(m.data) % 1000) for t, m in b.read('/micro_ros_arduino_subscriber')]
    if len(im) < 100 or len(o) < 10 or not ard:
        print('need /zed/zed_node/imu/data, /zed/zed_node/odom and /micro_ros_arduino_subscriber in the bag')
        return
    # jolt: change of horizontal acceleration over ~0.05 s (gravity and slow tilts drop out)
    dt = np.median(np.diff(im[:, 0]))
    k = max(1, int(round(0.05 / max(dt, 1e-4))))
    ax = im[k:, 1] - im[:-k, 1]
    ay = im[k:, 2] - im[:-k, 2]
    jolt_t = im[k:, 0]
    jolt = np.hypot(ax, ay)
    AT = np.array([a[0] for a in ard])
    AV = np.array([a[1] for a in ard])

    def throttle_at(t):
        i = np.searchsorted(AT, t) - 1
        return AV[max(i, 0)]

    def speed_at(t, w=0.3):
        i = np.searchsorted(o[:, 0], t)
        j = np.searchsorted(o[:, 0], t - w)
        if i >= len(o) or i <= j:
            return None
        return math.hypot(o[i, 1] - o[j, 1], o[i, 2] - o[j, 2]) / max(o[i, 0] - o[j, 0], 1e-3)

    def peak(t, w=0.4):
        m = (jolt_t > t - w) & (jolt_t < t + w)
        return float(jolt[m].max()) if m.any() else 0.0

    contacts, brakes = [], []
    t = o[0, 0] + 1.0
    while t < o[-1, 0] - 1.0:
        v0, v1 = speed_at(t - 0.2), speed_at(t + 0.5)
        thr_on = throttle_at(t - 0.1) != STOP_THROTTLE and throttle_at(t + 0.4) != STOP_THROTTLE
        if v0 is not None and v1 is not None and v0 > 0.2 and v1 < 0.05:
            (contacts if thr_on else brakes).append((t, peak(t)))
            t += 2.0
            continue
        t += 0.1
    moving = [float(jolt[i]) for i in range(0, len(jolt), 5)
              if (speed_at(jolt_t[i]) or 0) > 0.2 and all(abs(jolt_t[i] - c[0]) > 1.5 for c in contacts + brakes)]
    print('== %s' % os.path.basename(path.rstrip('/')))
    print('   contacts (throttle on, stopped): %d  jolt %s' % (len(contacts), ' '.join('%.1f' % c[1] for c in contacts)))
    print('   normal braking (throttle to stop): %d  jolt %s' % (len(brakes), ' '.join('%.1f' % c[1] for c in brakes)))
    if moving:
        print('   plain driving: 99th percentile jolt %.1f, max %.1f (m/s^2 change over 0.05 s)'
              % (np.percentile(moving, 99), max(moving)))
    if contacts:
        lo = min(c[1] for c in contacts)
        hi = max([b2[1] for b2 in brakes] + ([np.percentile(moving, 99.5)] if moving else []) + [0.0])
        if lo > 1.2 * hi:
            print('   SEPARATES: every contact above %.1f, braking/driving below %.1f -> bump_threshold ~%.1f'
                  % (lo, hi, (lo + hi) / 2))
        else:
            print('   does NOT separate cleanly (weakest contact %.1f vs strongest braking/driving %.1f):'
                  ' an IMU bump detector would misfire' % (lo, hi))


def hold(path):
    b = Bag(path)
    z = odom(b)
    s = odom(b, '/sar/odom')
    ard = [(t, int(m.data) % 1000) for t, m in b.read('/micro_ros_arduino_subscriber')]
    if len(s) < 10:
        print('no /sar/odom in the bag (was the localizer running?)')
        return
    AT = np.array([a[0] for a in ard]) if ard else np.array([0.0])
    AV = np.array([a[1] for a in ard]) if ard else np.array([STOP_THROTTLE])
    print('== %s: stops with the throttle on stop for >= 5 s' % os.path.basename(path.rstrip('/')))
    t0 = None
    n = 0
    for t, v in list(zip(AT, AV)) + [(min(AT[-1], z[-1, 0]), -1)]:
        if v == STOP_THROTTLE and t0 is None:
            t0 = t
        elif v != STOP_THROTTLE and t0 is not None:
            a, e = t0 + 1.0, t           # skip the roll after the stop
            if e - a >= 5.0:
                zs = z[(z[:, 0] >= a) & (z[:, 0] <= e)]
                ss = s[(s[:, 0] >= a) & (s[:, 0] <= e)]
                if len(zs) > 2 and len(ss) > 2:
                    n += 1
                    dz = float(np.max(np.hypot(zs[:, 1] - zs[0, 1], zs[:, 2] - zs[0, 2])))
                    ds = float(np.max(np.hypot(ss[:, 1] - ss[0, 1], ss[:, 2] - ss[0, 2])))
                    flag = '  <- camera slid, car held' if dz > 0.25 and ds < 0.1 else \
                        ('  <- PROBLEM: the car\'s position moved while stopped' if ds > 0.25 else '')
                    print('   %5.0f s, %4.0f s still: camera tracking moved %.2f m, car position moved %.2f m%s'
                          % (a - z[0, 0], e - a, dz, ds, flag))
            t0 = None
    if not n:
        print('   no stops found (is micro_ros_arduino_subscriber in the bag?)')


if __name__ == '__main__':
    if len(sys.argv) < 3 or sys.argv[1] not in ('loops', 'bumps', 'hold'):
        print(__doc__)
        sys.exit(1)
    {'loops': lambda a: loops(a), 'bumps': lambda a: bumps(a[0]), 'hold': lambda a: hold(a[0])}[sys.argv[1]](sys.argv[2:])
