"""tools/manual_drive_report.py on a made-up hand-driven bag with known answers."""
import math
import os
import sqlite3
import struct
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, '..')
sys.path.insert(0, os.path.join(ROOT, 'tools'))

from sar_mission.core.course import course_prior, load_course  # noqa: E402

COURSE = os.path.join(ROOT, 'config', 'course_squash.yaml')
R_LEFT, R_RIGHT, SPEED, LAG = 1.50, 1.80, 0.40, 0.5
EXTRA = (5.0, 1.6)          # an object that is not in the course file


class W(object):
    """Minimal CDR writer (little endian, alignment from after the 4-byte header)."""
    def __init__(self):
        self.b = bytearray(b'\x00\x01\x00\x00')

    def _al(self, n):
        while (len(self.b) - 4) % n:
            self.b.append(0)

    def i32(self, v):
        self._al(4)
        self.b += struct.pack('<i', v)

    def u32(self, v):
        self._al(4)
        self.b += struct.pack('<I', v)

    def f32(self, v):
        self._al(4)
        self.b += struct.pack('<f', v)

    def f64(self, *v):
        self._al(8)
        self.b += struct.pack('<%dd' % len(v), *v)

    def s(self, txt):
        d = txt.encode() + b'\x00'
        self.u32(len(d))
        self.b += d

    def header(self, t, frame):
        self.i32(int(t))
        self.u32(int((t % 1) * 1e9))
        self.s(frame)


def odom_msg(t, x, y, yaw):
    w = W()
    w.header(t, 'odom')
    w.s('base_link')
    w.f64(x, y, 0.0)
    w.f64(0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2))
    w.f64(*([0.0] * 36))
    w.f64(0.0, 0.0, 0.0)
    w.f64(0.0, 0.0, 0.0)
    w.f64(*([0.0] * 36))
    return bytes(w.b)


def imu_msg(t, pitch_deg):
    p = math.radians(pitch_deg) / 2
    w = W()
    w.header(t, 'imu')
    w.f64(0.0, math.sin(p), 0.0, math.cos(p))
    for _ in range(3):
        if _:
            w.f64(0.0, 0.0, 0.0)
        w.f64(*([0.0] * 9))
    w.f64(0.0, 0.0, 9.8)
    w.f64(*([0.0] * 9))
    return bytes(w.b)


def int_msg(v):
    w = W()
    w.i32(v)
    return bytes(w.b)


def scan_msg(t, ranges, amin, inc):
    w = W()
    w.header(t, 'scan')
    for v in (amin, amin + inc * (len(ranges) - 1), inc, 0.0, 0.1, 0.1, 5.0):
        w.f32(v)
    w.u32(len(ranges))
    w.b += np.asarray(ranges, dtype='<f4').tobytes()
    w.u32(0)
    return bytes(w.b)


def schedule():
    """(seconds, steering, throttle): the MANUAL_DRIVE.md route, shortened."""
    s = [(2.0, 97, 100)]
    for _ in range(3):
        s += [(4.0, 97, 104), (3.0, 97, 100)]
    s += [(6.0, 60, 104), (3.0, 97, 100), (6.0, 134, 104), (3.0, 97, 100)]
    s += [(2.0, 97, 90), (3.0, 97, 100)]
    return s


def make_bag(folder):
    course = load_course(COURSE)
    prior = course_prior(course)
    occ = prior.occ.copy()
    r, c = prior.cell(np.array([EXTRA[0]]), np.array([EXTRA[1]]))
    occ[int(r[0]) - 3:int(r[0]) + 4, int(c[0]) - 3:int(c[0]) + 4] = True
    os.makedirs(folder)
    con = sqlite3.connect(os.path.join(folder, 'm_0.db3'))
    con.execute('CREATE TABLE topics (id INTEGER PRIMARY KEY, name TEXT, type TEXT)')
    con.execute('CREATE TABLE messages (id INTEGER PRIMARY KEY, topic_id INTEGER, timestamp INTEGER, data BLOB)')
    topics = {'/micro_ros_arduino_subscriber': 'std_msgs/msg/Int32', '/zed/zed_node/odom': 'nav_msgs/msg/Odometry',
              '/sar/odom': 'nav_msgs/msg/Odometry', '/zed/zed_node/imu/data': 'sensor_msgs/msg/Imu',
              '/sar/scan': 'sensor_msgs/msg/LaserScan'}
    ids = {}
    for i, (n, ty) in enumerate(topics.items()):
        ids[n] = i + 1
        con.execute('INSERT INTO topics VALUES (?, ?, ?)', (i + 1, n, ty))
    rows = []

    def put(name, t, data):
        rows.append((ids[name], int(t * 1e9), data))

    x, y, h = 0.75, 0.75, 0.0    # on the SW start mark, heading +x
    v = 0.0
    dt = 0.01
    t0 = 1000.0
    t = 0.0
    cmds = []
    for dur, st, th in schedule():
        cmds.append((t, st, th))
        t += dur
    end = t
    t = 0.0
    k = 0
    amin, inc, nb = -math.radians(45), math.radians(1.0), 91
    last_brake = -10.0
    prev_th = 100
    while t < end:
        st, th = [(s2, t2) for (tc, s2, t2) in cmds if tc <= t][-1]
        if th != prev_th and th == 100:
            last_brake = t
        prev_th = th
        since = t - [tc for (tc, _, _) in cmds if tc <= t][-1]
        target = SPEED if (th > 100 and since >= LAG) else (-SPEED if (th <= 95 and since >= LAG) else 0.0)
        v += np.clip(target - v, -0.5 * dt / 0.5, 0.5 * dt / 0.5)
        kappa = 0.0 if st == 97 else (1.0 / R_LEFT if st < 97 else -1.0 / R_RIGHT)
        h += v * kappa * dt
        x += v * math.cos(h) * dt
        y += v * math.sin(h) * dt
        if k % 33 == 0:
            put('/zed/zed_node/odom', t0 + t, odom_msg(t0 + t, x - 0.75, y - 0.75, h))
            put('/sar/odom', t0 + t, odom_msg(t0 + t, x - 0.75, y - 0.75, h))   # starts at zero, as on the car
        if k % 10 == 0:
            pitch = -5.7 + (2.0 if t - last_brake < 0.5 else 0.0)
            put('/zed/zed_node/imu/data', t0 + t, imu_msg(t0 + t, pitch))
        if k % 10 == 0:
            put('/micro_ros_arduino_subscriber', t0 + t, int_msg(st * 1000 + th))
        if k % 40 == 0:
            sx, sy = x + 0.2 * math.cos(h), y + 0.2 * math.sin(h)
            rr = np.full(nb, np.inf)
            for b in range(nb):
                a = h + amin + inc * b
                for d in np.arange(0.15, 4.0, 0.04):
                    rc = prior.cell(np.array([sx + d * math.cos(a)]), np.array([sy + d * math.sin(a)]))
                    if not prior.inside(rc[0], rc[1])[0] or occ[int(rc[0][0]), int(rc[1][0])]:
                        rr[b] = d
                        break
            put('/sar/scan', t0 + t, scan_msg(t0 + t, rr, amin, inc))
        t += dt
        k += 1
    con.executemany('INSERT INTO messages (topic_id, timestamp, data) VALUES (?, ?, ?)', rows)
    con.commit()
    con.close()


def test_report_measures_the_made_up_car(tmp_path):
    bag = str(tmp_path / 'manual_bag')
    make_bag(bag)
    out_json = str(tmp_path / 'car.json')
    # the made-up car starts at (0.75, 0.75): the course file with that start mark
    import re
    course = str(tmp_path / 'course.yaml')
    with open(os.path.join(ROOT, 'config', 'course_squash.yaml')) as f:
        text = f.read()
    with open(course, 'w') as f:
        f.write(re.sub(r'SW: \{x: [0-9.]+, y: [0-9.]+, heading: 0\}', 'SW: {x: 0.75, y: 0.75, heading: 0}', text, count=1))
    res = subprocess.run([sys.executable, os.path.join(ROOT, 'tools', 'manual_drive_report.py'), bag,
                          '--json', out_json, '--marks', '0.75,0.75', '--course', course],
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True,
                         env=dict(os.environ, PYTHONPATH=ROOT))
    print(res.stdout)
    assert res.returncode == 0
    import json
    m = json.load(open(out_json))
    assert abs(m['speed'] - SPEED) < 0.04
    assert abs(m['turn_radius_left'] - R_LEFT) < 0.12
    assert abs(m['turn_radius_right'] - R_RIGHT) < 0.12
    assert abs(m['lag_on'] - LAG) < 0.2
    assert m['reverse'] is True
    assert '(5.0, 1.5)' in res.stdout or '(5.0, 2.0)' in res.stdout     # the unmapped object is found
    assert 'off by 0.00 m' in res.stdout                               # standing on the mark at the start
