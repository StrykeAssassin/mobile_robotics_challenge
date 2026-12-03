#!/usr/bin/env python3
"""Turn a hand-driven run (MANUAL_DRIVE.md route) into numbers for the simulator and the driver.

Run it on the laptop (standard library + numpy; no ROS needed):

    python3 tools/manual_drive_report.py ~/Desktop/robotics/session_1203/bags/manual_1203_101500 \
        --start SW --marks "2.0,0.75;4.86,3.19;7.5,0.75" --cards "1.0,3.19;4.86,6.0"
    python3 tools/manual_drive_report.py <bag> --json car_model.json   # then:
    python3 tools/offline_sim.py --car-model car_model.json ...

What it measures (each section says which topics it used):
  1. commands   what the car was told: steering/throttle sent to the Arduino
                (micro_ros_arduino_subscriber, value = steering*1000 + throttle), else /cmd_vel
  2. speed      steady speed at each throttle value, driving straight
  3. response   delay from a go command to moving; how far and how long it rolls after a stop
  4. turning    turn radius for each steering value, left and right (full lock = the planner's turn_radius)
  5. reverse    did each reverse command move the car backwards, how fast, after how long
  6. pitch      camera pitch at rest and the swing after braking / reversing (floor_from_imu limits)
  7. scan       every depth-scan hit checked against the course map: share that hits nothing on the
                map (phantom), by range, plus where unmapped hits cluster (people, bags, a moved box)
  8. marks      where the car stopped, and how far the localizer was from each taped mark (--marks)
  9. cards      card reads against distance to the cards you placed (--cards)
Then a block of suggested settings, and --json writes them for offline_sim.py --car-model.
"""
import argparse
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
from bagread import Bag  # noqa: E402

ARDUINO = '/micro_ros_arduino_subscriber'
STRAIGHT = 97          # firmware zeroSteering
STOP = 100             # firmware zeroThrottle
REV_MAX = 95           # firmware backwardCap: <= 95 is reverse


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def pts(text):
    out = []
    for p in (text or '').replace(' ', '').split(';'):
        if p:
            x, y = p.split(',')
            out.append((float(x), float(y)))
    return out


def med(v):
    return float(np.median(v)) if len(v) else float('nan')


# ---------------------------------------------------------------------------------------------- data
def commands(bag):
    """(t, steer, throttle) arrays. From the Arduino topic if recorded, else derived from /cmd_vel."""
    if ARDUINO in bag.topics:
        rows = [(t, m.data // 1000, m.data % 1000) for t, m in bag.read(ARDUINO)]
        if rows:
            a = np.array(rows, dtype=float)
            return a[:, 0], a[:, 1], a[:, 2], 'arduino'
    rows = []
    if '/cmd_vel' in bag.topics:
        for t, m in bag.read('/cmd_vel'):
            v, w = m.linear[0], m.angular[2]
            thr = STOP if abs(v) < 1e-3 else (104 if v > 0 else 90)
            st = STRAIGHT if abs(w) < 1e-3 else (STRAIGHT + 40 * np.sign(w))    # sign only: not the real servo
            rows.append((t, st, thr))
    if not rows:
        return np.zeros(0), np.zeros(0), np.zeros(0), 'none'
    a = np.array(rows, dtype=float)
    return a[:, 0], a[:, 1], a[:, 2], 'cmd_vel'


def odometry(bag, topic, hz=20.0):
    rows = [(t, m.x, m.y, m.yaw) for t, m in bag.read(topic)]
    if len(rows) < 10:
        return None
    a = np.array(rows)
    a = a[np.argsort(a[:, 0])]
    t = np.arange(a[0, 0], a[-1, 0], 1.0 / hz)
    x = np.interp(t, a[:, 0], a[:, 1])
    y = np.interp(t, a[:, 0], a[:, 2])
    yaw = np.interp(t, a[:, 0], np.unwrap(a[:, 3]))
    # signed speed along the heading and yaw rate, over +-0.15 s
    k = max(1, int(0.15 * hz))
    v = np.zeros_like(t)
    w = np.zeros_like(t)
    dx, dy = x[2 * k:] - x[:-2 * k], y[2 * k:] - y[:-2 * k]
    h = yaw[k:-k]
    v[k:-k] = (dx * np.cos(h) + dy * np.sin(h)) / (2 * k / hz)
    w[k:-k] = (yaw[2 * k:] - yaw[:-2 * k]) / (2 * k / hz)
    return {'t': t, 'x': x, 'y': y, 'yaw': yaw, 'v': v, 'w': w, 'hz': hz}


def cmd_at(ct, cs, cth, t):
    """Command in force at times t (last one received before; STOP if > 0.5 s old: firmware timeout)."""
    i = np.searchsorted(ct, t, side='right') - 1
    st = np.where(i >= 0, cs[np.clip(i, 0, None)], STRAIGHT)
    th = np.where(i >= 0, cth[np.clip(i, 0, None)], STOP)
    stale = (i < 0) | (t - ct[np.clip(i, 0, None)] > 0.5)
    return np.where(stale, STRAIGHT, st), np.where(stale, STOP, th)


def runs(values, t, min_len):
    """[(i0, i1)] stretches where values stay the same for at least min_len seconds."""
    out = []
    i = 0
    n = len(values)
    while i < n:
        j = i
        while j + 1 < n and values[j + 1] == values[i]:
            j += 1
        if t[j] - t[i] >= min_len:
            out.append((i, j))
        i = j + 1
    return out


# ------------------------------------------------------------------------------------------ sections
def section_commands(src, ct, cs, cth):
    print('\n1. COMMANDS (from %s)' % src)
    if src == 'none':
        print('   no commands recorded: sections 2-5 need %s (or /cmd_vel)' % ARDUINO)
        return
    if src == 'cmd_vel':
        print('   %s not in the bag: using /cmd_vel. In hand mode /cmd_vel is NOT what drives the car,' % ARDUINO)
        print('   and steering below is only its sign. Record with manual:=true (or check the topic name).')
    dur = ct[-1] - ct[0] if len(ct) > 1 else 0.0
    print('   %d messages over %.0f s (%.1f per s)' % (len(ct), dur, len(ct) / max(dur, 1e-6)))
    vals, cnt = np.unique(cth, return_counts=True)
    print('   throttle values: ' + ', '.join('%d (%d)' % (v, c) for v, c in zip(vals, cnt)))
    vals, cnt = np.unique(cs, return_counts=True)
    print('   steering values: ' + ', '.join('%d (%d)' % (v, c) for v, c in zip(vals, cnt)))


def section_speed(od, st, th):
    print('\n2. SPEED driving straight (steering within 3 of %d, runs of 1.5 s or more, first 1.0 s dropped)' % STRAIGHT)
    out = {}
    straight = np.abs(st - STRAIGHT) <= 3
    key = np.where(straight, th, -1)
    for i0, i1 in runs(key, od['t'], 1.5):
        if key[i0] <= STOP:
            continue
        sel = slice(np.searchsorted(od['t'], od['t'][i0] + 1.0), i1 + 1)
        out.setdefault(int(key[i0]), []).append(med(od['v'][sel]))
    if not out:
        print('   no straight forward runs found')
    for k in sorted(out):
        print('   throttle %d: %.2f m/s  (%d runs: %s)' % (k, med(out[k]), len(out[k]),
                                                       ', '.join('%.2f' % v for v in out[k])))
    return dict((k, med(v)) for k, v in out.items())


def section_response(od, th):
    print('\n3. RESPONSE')
    t, v = od['t'], od['v']
    lags, rolls, roll_t = [], [], []
    fwd = th > STOP
    for i in range(1, len(t)):
        if fwd[i] and not fwd[i - 1]:
            # from standing: stopped for the 1 s before
            j0 = np.searchsorted(t, t[i] - 1.0)
            if np.all(np.abs(v[j0:i]) < 0.03):
                k = i + np.argmax(np.abs(v[i:i + int(4 * od['hz'])]) > 0.05)
                if k > i:
                    lags.append(t[k] - t[i])
        if (not fwd[i]) and fwd[i - 1] and th[i] == STOP and v[i] > 0.1:
            k = i + np.argmax(np.abs(v[i:]) < 0.03)
            if k > i:
                d = float(np.sum(v[i:k]) / od['hz'])
                rolls.append(d)
                roll_t.append(t[k] - t[i])
    print('   go -> moving: %s s  (median %.2f, %d starts)' % (', '.join('%.2f' % a for a in lags[:12]),
                                                               med(lags), len(lags)))
    print('   stop -> standing: rolls %s m in %s s  (median %.2f m, %.2f s)' % (
        ', '.join('%.2f' % a for a in rolls[:12]), ', '.join('%.1f' % a for a in roll_t[:12]),
        med(rolls), med(roll_t)))
    return {'lag_on': med(lags), 'roll': med(rolls), 'roll_time': med(roll_t)}


def section_turning(od, st, th):
    print('\n4. TURNING (constant steering, moving, runs of 1.5 s or more)')
    t, v, w = od['t'], od['v'], od['w']
    key = np.where(np.abs(v) > 0.1, st, -1)
    res = {}
    for i0, i1 in runs(key, t, 1.5):
        s = int(key[i0])
        if s < 0 or abs(s - STRAIGHT) <= 3:
            continue
        sel = slice(np.searchsorted(t, t[i0] + 0.5), i1 + 1)     # servo lag
        vv, ww = v[sel], w[sel]
        ok = np.abs(ww) > 0.05
        if ok.sum() < 5:
            continue
        r = med(np.abs(vv[ok] / ww[ok]))
        side = 'left' if med(ww[ok] * np.sign(vv[ok])) > 0 else 'right'
        res.setdefault((s, side), []).append(r)
    if not res:
        print('   no turning runs found')
    for (s, side) in sorted(res):
        print('   steering %3d (%-5s): radius %.2f m  (%d runs)' % (s, side, med(res[(s, side)]), len(res[(s, side)])))
    lock = {}
    for side in ('left', 'right'):
        c = [(abs(s - STRAIGHT), r) for (s, sd), r in res.items() if sd == side]
        if c:
            far = max(a for a, _ in c)
            lock[side] = med([x for a, r in c if a == far for x in r])
    if lock:
        print('   full lock: ' + ', '.join('%s %.2f m' % kv for kv in sorted(lock.items())))
    return lock


def section_reverse(od, th):
    print('\n5. REVERSE (throttle <= %d)' % REV_MAX)
    t, v = od['t'], od['v']
    rev = th <= REV_MAX
    eps = runs(rev.astype(int), t, 0.3)
    out = []
    for i0, i1 in eps:
        if not rev[i0]:
            continue
        j1 = min(len(t) - 1, np.searchsorted(t, t[i1] + 1.0))
        seg = v[i0:j1 + 1]
        back = np.nonzero(seg < -0.05)[0]
        lag = (t[i0 + back[0]] - t[i0]) if len(back) else float('nan')
        dist = float(np.sum(seg) / od['hz'])
        out.append((t[i1] - t[i0], lag, dist, float(seg.min())))
    if not out:
        print('   no reverse commands')
        return {}
    moved = [o for o in out if o[2] < -0.10]
    print('   %d reverse commands, %d moved the car back more than 0.10 m' % (len(out), len(moved)))
    for d, lag, dist, vmin in out[:12]:
        print('     %.1f s command: %s, moved %+.2f m, fastest %.2f m/s' % (
            d, 'back after %.2f s' % lag if lag == lag else 'never went back', dist, -vmin))
    return {'reverse_works': len(moved) >= max(1, len(out) // 2),
            'reverse_lag': med([o[1] for o in moved]), 'reverse_speed': med([-o[3] for o in moved])}


def _steady(x, t, min_len, tol):
    """[(i0, i1)] stretches at least min_len s long where x stays within tol of its running median."""
    out, i, n = [], 0, len(x)
    while i < n:
        j = i
        while j + 1 < n and abs(x[j + 1] - np.median(x[i:j + 2])) <= tol:
            j += 1
        if t[j] - t[i] >= min_len:
            out.append((i, j))
        i = j + 1
    return out


def section_motion(od):
    """Sections 2-5 from the odometry alone (when the steering/throttle commands were not recorded)."""
    t, v, w, hz = od['t'], od['v'].copy(), od['w'].copy(), od['hz']
    print('\n2-5. MOTION FROM ODOMETRY ONLY (no usable commands: speeds and radii as driven)')
    bad = (np.abs(v) > 1.5) | (np.abs(w) > 3.0)          # ZED tracking jumps, not motion
    k = int(0.4 * hz)
    for i in np.nonzero(bad)[0]:
        bad[max(0, i - k):i + k + 1] = True
    if bad.any():
        print('   (%.0f s around ZED tracking jumps left out)' % (bad.sum() / hz))
    v[bad] = 0.0
    w[bad] = 0.0
    fwd = float(np.sum(np.clip(v, 0, None)) / hz)
    back = float(-np.sum(np.clip(v, None, 0)) / hz)
    moving = np.abs(v) > 0.05
    print('   %.0f s recorded, moving %.0f s: %.1f m forwards, %.1f m backwards, fastest %.2f m/s' % (
        t[-1] - t[0], moving.sum() / hz, fwd, back, float(np.max(np.abs(v)))))
    # speed: steady forward stretches
    spd = [med(v[i0:i1 + 1]) for i0, i1 in _steady(v, t, 1.5, 0.06) if med(v[i0:i1 + 1]) > 0.1]
    if spd:
        lv = sorted(set(round(x / 0.05) * 0.05 for x in spd))
        print('   steady speeds (1.5 s or more): ' + ', '.join('%.2f' % x for x in sorted(spd)) + ' m/s')
    else:
        print('   no steady stretch of 1.5 s')
    # turning: steady yaw rate while moving
    rad = {'left': [], 'right': []}
    for i0, i1 in _steady(w, t, 1.0, 0.08):
        vv, ww = v[i0:i1 + 1], w[i0:i1 + 1]
        if med(np.abs(vv)) < 0.1 or med(np.abs(ww)) < 0.15:
            continue
        r = med(np.abs(vv / np.where(np.abs(ww) > 1e-3, ww, 1e-3)))
        rad['left' if med(ww * np.sign(vv)) > 0 else 'right'].append(r)
    lock = {}
    for side in ('left', 'right'):
        if rad[side]:
            lock[side] = float(np.percentile(rad[side], 10))
            print('   turning %-5s: tightest about %.2f m (%d stretches, median %.2f m)' % (
                side, lock[side], len(rad[side]), med(rad[side])))
        else:
            print('   turning %-5s: no steady turn of 1 s' % side)
    # stops: from moving to standing
    rolls, rt = [], []
    i = 1
    while i < len(t):
        if abs(v[i - 1]) > 0.15 and abs(v[i]) <= abs(v[i - 1]):
            j = i
            while j < len(t) and abs(v[j]) > 0.03 and np.sign(v[j]) == np.sign(v[i - 1]):
                j += 1
            if j < len(t) and abs(v[j]) <= 0.03 and t[j] - t[i] < 3.0:
                k = i
                while k > 0 and abs(v[k - 1]) >= abs(v[k]) - 0.01:   # back to where it started slowing
                    k -= 1
                rolls.append(float(np.sum(np.abs(v[k:j])) / hz))
                rt.append(t[j] - t[k])
                i = j
        i += 1
    if rolls:
        print('   stops: slowing to standing took %.1f s / %.2f m (median of %d)' % (med(rt), med(rolls), len(rolls)))
    # reverse
    revs = [(i0, i1) for i0, i1 in runs((v < -0.05).astype(int), t, 0.3) if v[i0] < -0.05]
    rev = {}
    if revs:
        sp = [float(-v[i0:i1 + 1].min()) for i0, i1 in revs]
        print('   reversing: %d times, fastest %.2f m/s' % (len(revs), max(sp)))
        rev = {'reverse_works': True, 'reverse_speed': med(sp), 'reverse_lag': float('nan')}
    else:
        print('   reversing: never')
    resp = {'roll': med(rolls), 'roll_time': med(rt)} if rolls else {}
    speed = {0: max(spd)} if spd else {}
    return speed, resp, lock, rev


def section_pitch(bag, ct, cth):
    print('\n6. PITCH (ZED IMU; negative = nose up)')
    try:
        from sar_mission.core.floor import tilt_from_quaternion
    except ImportError:
        print('   (sar_mission not importable)')
        return {}
    rows = [(t,) + tilt_from_quaternion(*m.q) for t, m in bag.read('/zed/zed_node/imu/data')]
    if not rows:
        print('   no IMU in the bag')
        return {}
    a = np.array(rows)
    base = med(a[:, 1])
    print('   median %.2f deg (5-95%%: %.2f to %.2f), roll median %.2f' % (
        base, np.percentile(a[:, 1], 5), np.percentile(a[:, 1], 95), med(a[:, 2])))
    ev = {'brake': [], 'reverse start': []}
    for i in range(1, len(ct)):
        name = None
        if cth[i] == STOP and cth[i - 1] > STOP:
            name = 'brake'
        elif cth[i] <= REV_MAX and cth[i - 1] > REV_MAX:
            name = 'reverse start'
        if name:
            sel = (a[:, 0] >= ct[i]) & (a[:, 0] <= ct[i] + 1.5)
            if sel.any():
                ev[name].append(float(np.max(np.abs(a[sel, 1] - base))))
    for k, v in ev.items():
        if v:
            print('   after %-13s: largest swing median %.1f deg, worst %.1f deg (%d events)' % (k, med(v), max(v), len(v)))
    return {'pitch_median': base, 'swing_brake': med(ev['brake']), 'swing_reverse': med(ev['reverse start'])}


def arena_odometry(bag, course, start):
    """Arena-frame poses. /sar/odom (the localizer's guarded odometry, jumps removed) if recorded, else
    the raw ZED odometry; both start at zero where the car started (sar_map starts identical to the ZED
    odometry), so they are placed on the course file's start mark for `start`."""
    src = '/sar/odom (localizer)'
    od = odometry(bag, '/sar/odom') if '/sar/odom' in bag.topics else None
    if od is None:
        od, src = odometry(bag, '/zed/zed_node/odom'), 'raw ZED odometry'
    if od is None or course is None:
        return None, 'none'
    s = course['starts'].get(start)
    if s is None:
        return None, 'none'
    c, si = math.cos(s.yaw), math.sin(s.yaw)
    x0, y0, h0 = od['x'][0], od['y'][0], od['yaw'][0]
    dx, dy = od['x'] - x0, od['y'] - y0
    c0, s0 = math.cos(-h0), math.sin(-h0)
    lx, ly = c0 * dx - s0 * dy, s0 * dx + c0 * dy
    od = dict(od)
    od['x'], od['y'] = s.x + c * lx - si * ly, s.y + si * lx + c * ly
    od['yaw'] = od['yaw'] - h0 + s.yaw
    return od, '%s, placed on the %s start mark (the car must have started there, facing along the wall)' % (src, start)


def section_scan(bag, pod, prior, offset, unknown_range, every):
    print('\n7. DEPTH SCAN against the course map (phantom = more than 0.30 m from anything on the map)')
    if pod is None or prior is None or '/sar/scan' not in bag.topics:
        print('   needs /sar/scan, a pose and the course file')
        return {}
    tot = ph = unk = 0
    bins = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0])
    b_tot = np.zeros(len(bins) - 1)
    b_ph = np.zeros(len(bins) - 1)
    near_tot = near_ph = 0
    cells = {}
    n = 0
    for k, (t, m) in enumerate(bag.read('/sar/scan')):
        if k % every:
            continue
        if t < pod['t'][0] or t > pod['t'][-1]:
            continue
        n += 1
        x = np.interp(t, pod['t'], pod['x'])
        y = np.interp(t, pod['t'], pod['y'])
        h = np.interp(t, pod['t'], pod['yaw'])
        r = np.asarray(m.ranges, dtype=float)
        a = m.angle_min + m.angle_increment * np.arange(len(r))
        ok = np.isfinite(r) & (r > m.range_min) & (r < m.range_max - 0.01)
        is_unk = ok & (np.abs(r - unknown_range) < 0.005)
        unk += int(is_unk.sum())
        ok &= ~is_unk
        if not ok.any():
            continue
        sx, sy = x + offset * math.cos(h), y + offset * math.sin(h)
        px, py = sx + r[ok] * np.cos(h + a[ok]), sy + r[ok] * np.sin(h + a[ok])
        d = prior.dist_at(px, py)
        bad = d > 0.30
        tot += int(ok.sum())
        ph += int(bad.sum())
        idx = np.clip(np.digitize(r[ok], bins) - 1, 0, len(bins) - 2)
        np.add.at(b_tot, idx, 1)
        np.add.at(b_ph, idx, bad)
        # the nearest hit within +-30 deg ahead: the one the driver reacts to
        front = np.abs(a[ok]) < math.radians(30)
        if front.any() and r[ok][front].min() < 1.5:
            near_tot += 1
            near_ph += int(bad[front][np.argmin(r[ok][front])])
        for qx, qy in zip(px[bad], py[bad]):
            c = (round(qx * 2) / 2.0, round(qy * 2) / 2.0)
            cells[c] = cells.get(c, 0) + 1
    if not tot:
        print('   no usable scans')
        return {}
    print('   %d scans, %d hits: %.0f%% phantom; %d beams at exactly %.2f m (missing depth, not counted)' % (
        n, tot, 100.0 * ph / tot, unk, unknown_range))
    print('   by range: ' + ', '.join('%.1f-%.1f m %.0f%% (%d)' % (bins[i], bins[i + 1], 100 * b_ph[i] / max(b_tot[i], 1),
                                                                b_tot[i]) for i in range(len(b_tot)) if b_tot[i]))
    if near_tot:
        print('   nearest obstacle ahead (+-30 deg, under 1.5 m) was phantom in %.0f%% of %d scans' % (
            100.0 * near_ph / near_tot, near_tot))
    top = sorted(cells.items(), key=lambda kv: -kv[1])[:8]
    if top:
        print('   most phantom hits near (x, y): ' + ', '.join('(%.1f, %.1f) %d' % (c[0], c[1], v) for c, v in top))
        print('   (a cluster that stays put is a real object missing from the course file; scattered = floor/noise)')
    return {'phantom_share': ph / float(tot), 'phantom_nearest_ahead': near_ph / float(max(near_tot, 1))}


def section_marks(pod, src, marks):
    print('\n8. STOPS (standing 1.5 s or more; pose from %s)' % src)
    if pod is None:
        print('   no pose')
        return {}
    still = (np.abs(pod['v']) < 0.02).astype(int)
    errs = []
    for i0, i1 in runs(still, pod['t'], 1.5):
        if not still[i0]:
            continue
        i = (i0 + i1) // 2
        x, y = pod['x'][i], pod['y'][i]
        line = '   t=%6.1f s  (%.2f, %.2f) heading %4.0f deg' % (pod['t'][i] - pod['t'][0], x, y,
                                                                  math.degrees(wrap(pod['yaw'][i])))
        if marks:
            d = [math.hypot(x - mx, y - my) for mx, my in marks]
            j = int(np.argmin(d))
            line += '  nearest mark %d (%.2f, %.2f): off by %.2f m' % (j + 1, marks[j][0], marks[j][1], d[j])
            if d[j] < 1.0:
                errs.append(d[j])
        print(line)
    if errs:
        print('   at the marks (stops within 1 m of one): median error %.2f m, worst %.2f m' % (med(errs), max(errs)))
    return {'mark_error': med(errs)} if errs else {}


def section_cards(bag, pod, cards):
    print('\n9. CARD READS (/sar/detections)')
    if '/sar/detections' not in bag.topics:
        print('   no detections in the bag (detector:=false?)')
        return {}
    frames = []
    for t, m in bag.read('/sar/detections'):
        try:
            d = json.loads(m.data)
        except ValueError:
            continue
        if d.get('frame', '') == 'sar_map':
            continue                 # map_diff positions, not camera frames
        read = [it for it in d.get('items', []) if not it.get('back') and (it.get('probs') or it.get('label'))]
        best = max([max((it.get('probs') or {'x': 0.0}).values()) for it in read] or [0.0])
        frames.append((t, len(read), best))
    print('   %d camera frames checked, %d with a classified card' % (len(frames), sum(1 for f in frames if f[1])))
    if not cards or pod is None or not frames:
        if not cards:
            print('   add --cards "x,y;..." (where you placed them) to get read rate by distance')
        return {}
    bins = [0.0, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 6.0]
    seen = np.zeros(len(bins) - 1)
    hit = np.zeros(len(bins) - 1)
    for t, nread, _ in frames:
        if t < pod['t'][0] or t > pod['t'][-1]:
            continue
        x = np.interp(t, pod['t'], pod['x'])
        y = np.interp(t, pod['t'], pod['y'])
        h = np.interp(t, pod['t'], pod['yaw'])
        dmin = None
        for cx, cy in cards:
            b = wrap(math.atan2(cy - y, cx - x) - h)
            if abs(b) < math.radians(45):            # in the camera's view
                d = math.hypot(cx - x, cy - y)
                dmin = d if dmin is None else min(dmin, d)
        if dmin is None:
            continue
        i = min(np.searchsorted(bins, dmin) - 1, len(bins) - 2)
        seen[i] += 1
        hit[i] += nread > 0
    print('   frames with a placed card in view, read rate by distance:')
    far = 0.0
    for i in range(len(seen)):
        if seen[i]:
            print('     %.1f-%.1f m: %3.0f%% of %d frames' % (bins[i], bins[i + 1], 100 * hit[i] / seen[i], seen[i]))
            if hit[i] / seen[i] >= 0.5:
                far = bins[i + 1]
    print('   read in at least half the frames out to about %.1f m' % far)
    return {'card_range_half': far}


def _ok(x):
    return x is not None and x == x


def suggestions(speed, resp, lock, rev, pitch, scan):
    print('\nSUGGESTED SETTINGS (check against what you saw before changing anything)')
    model = {}
    if lock:
        rl, rr = lock.get('left'), lock.get('right')
        both = [r for r in (rl, rr) if r]
        model['turn_radius'] = round(max(both), 2)
        print('   car.yaml  turn_radius: %.2f   (the larger side: arcs must work both ways; now 1.65)' % max(both))
        if rl and rr:
            model['turn_radius_left'], model['turn_radius_right'] = round(rl, 2), round(rr, 2)
            print('             turn_radius_left: %.2f  turn_radius_right: %.2f' % (rl, rr))
            if abs(rl - rr) / max(rl, rr) > 0.08:
                print('             left and right differ by more than 8%: set both')
    if speed:
        model['speed_by_throttle'] = dict((str(k), round(v, 3)) for k, v in speed.items())
        k = min(speed)
        model['speed'] = round(speed[k], 3)
        print('   sim       --speed %.2f  (%s; 0.35 assumed so far)' % (speed[k], 'throttle %d' % k if k else 'fastest steady speed driven'))
    if _ok(resp.get('lag_on')):
        model['lag_on'] = round(resp['lag_on'], 2)
    if _ok(resp.get('roll_time')):
        model['decel_time'] = round(max(resp['roll_time'] - 0.4, 0.2), 2)
        model['lag_off'] = 0.4
        print('   sim       lag_on %.2f s, stops in %.1f s / %.2f m (assumed 0.95 s, 1.2 s, 0.3-0.4 m)' % (
            resp.get('lag_on', float('nan')), resp['roll_time'], resp.get('roll', float('nan'))))
        print('   driver    stopping distance at this speed: %.2f m -> keep clearance above it' % resp.get('roll', 0))
    if rev:
        model['reverse'] = bool(rev.get('reverse_works'))
        print('   reverse   %s (lag %.2f s, %.2f m/s)' % ('works' if rev.get('reverse_works') else 'UNRELIABLE',
                                                       rev.get('reverse_lag', float('nan')), rev.get('reverse_speed', float('nan'))))
    if pitch:
        print('   floor     camera_pitch_deg %.1f; swings %.1f deg braking, %.1f reversing' % (
            pitch['pitch_median'], pitch.get('swing_brake', float('nan')), pitch.get('swing_reverse', float('nan'))))
    if scan:
        print('   scan      %.0f%% phantom hits (2 Dec mission: 44%% of obstacle events); nearest-ahead phantom %.0f%%' % (
            100 * scan['phantom_share'], 100 * scan['phantom_nearest_ahead']))
    return model


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('bag')
    ap.add_argument('--course', default='squash', help='course yaml (squash = config/course_squash.yaml)')
    ap.add_argument('--start', default='SW', help='start corner or colour (used if the bag has no /sar/odom)')
    ap.add_argument('--marks', default='', help='taped marks "x,y;x,y" in arena metres')
    ap.add_argument('--cards', default='', help='card positions "x,y;x,y" in arena metres')
    ap.add_argument('--sensor-offset', type=float, default=0.2)
    ap.add_argument('--unknown-range', type=float, default=1.2)
    ap.add_argument('--scan-every', type=int, default=2, help='use every Nth scan (speed)')
    ap.add_argument('--json', default='', help='write the measured car model here (offline_sim.py --car-model)')
    a = ap.parse_args()

    bag = Bag(a.bag)
    print('bag %s: %s' % (a.bag, ', '.join(sorted(bag.topics))))
    course = prior = None
    try:
        from sar_mission.core.course import corner_for, course_prior, load_course
        path = os.path.join(os.path.dirname(HERE), 'config', 'course_squash.yaml') if a.course == 'squash' else a.course
        course = load_course(path)
        prior = course_prior(course)
        start = corner_for(a.start, course)
    except Exception as e:   # noqa: BLE001
        print('(course file not used: %s)' % e)
        start = a.start.upper()

    ct, cs, cth, src = commands(bag)
    section_commands(src, ct, cs, cth)
    od = odometry(bag, '/zed/zed_node/odom')
    speed, resp, lock, rev, pitch = {}, {}, {}, {}, {}
    if od is None:
        print('\nno ZED odometry: sections 2-5 skipped')
    elif src != 'arduino' or len(np.unique(cs)) * len(np.unique(cth)) <= 1:
        if src == 'arduino':
            print('   (every command was steering %d, throttle %d: that is car_control idling. The remote does not'
                  % (cs[0], cth[0]))
            print('    drive the car through this topic: run "ros2 topic info -v %s" while driving by hand)' % ARDUINO)
        speed, resp, lock, rev = section_motion(od)
    elif len(ct):
        st, th = cmd_at(ct, cs, cth, od['t'])
        speed = section_speed(od, st, th)
        resp = section_response(od, th)
        lock = section_turning(od, st, th) if src == 'arduino' else {}
        if src != 'arduino':
            print('\n4. TURNING skipped: needs the real steering values (%s)' % ARDUINO)
        rev = section_reverse(od, th)
    pitch = section_pitch(bag, ct, cth)
    pod, psrc = arena_odometry(bag, course, start)
    scan = section_scan(bag, pod, prior, a.sensor_offset, a.unknown_range, max(1, a.scan_every))
    section_marks(pod, psrc, pts(a.marks))
    section_cards(bag, pod, pts(a.cards))
    model = suggestions(speed, resp, lock, rev, pitch, scan)
    if a.json:
        model['source'] = os.path.basename(os.path.normpath(a.bag))
        with open(a.json, 'w') as f:
            json.dump(model, f, indent=1)
        print('\nwrote %s' % a.json)


if __name__ == '__main__':
    main()
