"""Read a ROS 2 (sqlite3 .db3) bag without ROS: the few message types our tools need.

Only the standard library and numpy: works on the laptop with no ROS and no `pip install rosbags`.
    from bagread import Bag
    bag = Bag('~/bags/mapping_run_1201_152507')
    for t, msg in bag.read('/zed/zed_node/odom'): ...
Supported: nav_msgs/Odometry, sensor_msgs/Imu, sensor_msgs/LaserScan, geometry_msgs/Twist,
std_msgs/String, std_msgs/Int32, nav_msgs/OccupancyGrid. t = the bag's receive time in seconds.
"""
import glob
import os
import sqlite3
import struct

import numpy as np


class _Cdr(object):
    def __init__(self, data):
        self.b = data
        self.p = 4                    # after the 4-byte encapsulation header

    def _align(self, n):
        off = (self.p - 4) % n
        if off:
            self.p += n - off

    def u32(self):
        self._align(4)
        v = struct.unpack_from('<I', self.b, self.p)[0]
        self.p += 4
        return v

    def i32(self):
        self._align(4)
        v = struct.unpack_from('<i', self.b, self.p)[0]
        self.p += 4
        return v

    def f32(self):
        self._align(4)
        v = struct.unpack_from('<f', self.b, self.p)[0]
        self.p += 4
        return v

    def f64s(self, n):
        self._align(8)
        v = struct.unpack_from('<%dd' % n, self.b, self.p)
        self.p += 8 * n
        return v

    def string(self):
        n = self.u32()
        s = self.b[self.p:self.p + n - 1].decode('utf-8', 'replace')
        self.p += n
        return s

    def f32seq(self):
        n = self.u32()
        v = np.frombuffer(self.b, dtype='<f4', count=n, offset=self.p).copy()
        self.p += 4 * n
        return v

    def i8seq(self):
        n = self.u32()
        v = np.frombuffer(self.b, dtype='i1', count=n, offset=self.p).copy()
        self.p += n
        return v

    def header(self):
        sec = self.i32()
        nsec = self.u32()
        frame = self.string()
        return sec + 1e-9 * nsec, frame


class Msg(object):
    def __init__(self, **kw):
        self.__dict__.update(kw)


def _odometry(c):
    stamp, frame = c.header()
    child = c.string()
    pos = c.f64s(3)
    q = c.f64s(4)
    c.f64s(36)
    lin = c.f64s(3)
    ang = c.f64s(3)
    return Msg(stamp=stamp, frame=frame, child=child, x=pos[0], y=pos[1], z=pos[2], q=q,
               yaw=float(np.arctan2(2 * (q[3] * q[2] + q[0] * q[1]), 1 - 2 * (q[1] ** 2 + q[2] ** 2))),
               vx=lin[0], wz=ang[2])


def _imu(c):
    stamp, frame = c.header()
    q = c.f64s(4)
    c.f64s(9)
    w = c.f64s(3)
    c.f64s(9)
    a = c.f64s(3)
    return Msg(stamp=stamp, frame=frame, q=q, gyro=w, accel=a)


def _scan(c):
    stamp, frame = c.header()
    v = [c.f32() for _ in range(7)]
    ranges = c.f32seq()
    return Msg(stamp=stamp, frame=frame, angle_min=v[0], angle_max=v[1], angle_increment=v[2],
               range_min=v[5], range_max=v[6], ranges=ranges)


def _twist(c):
    lin = c.f64s(3)
    ang = c.f64s(3)
    return Msg(linear=lin, angular=ang)


def _int32(c):
    return Msg(data=c.i32())


def _string(c):
    return Msg(data=c.string())


def _grid(c):
    stamp, frame = c.header()
    c.i32()
    c.u32()                           # map_load_time
    res = c.f32()
    w = c.u32()
    h = c.u32()
    o = c.f64s(7)
    data = c.i8seq()
    return Msg(stamp=stamp, frame=frame, res=res, width=w, height=h, ox=o[0], oy=o[1],
               data=data.reshape(h, w))


PARSERS = {'nav_msgs/msg/Odometry': _odometry, 'sensor_msgs/msg/Imu': _imu,
           'sensor_msgs/msg/LaserScan': _scan, 'geometry_msgs/msg/Twist': _twist,
           'std_msgs/msg/String': _string, 'std_msgs/msg/Int32': _int32, 'nav_msgs/msg/OccupancyGrid': _grid}


class Bag(object):
    def __init__(self, folder):
        folder = os.path.expanduser(folder)
        dbs = sorted(glob.glob(os.path.join(folder, '*.db3'))) if os.path.isdir(folder) else [folder]
        if not dbs:
            raise IOError('no .db3 in %s' % folder)
        self.dbs = dbs
        self.topics = {}
        for db in dbs:
            con = sqlite3.connect(db)
            for tid, name, typ in con.execute('SELECT id, name, type FROM topics'):
                self.topics[name] = typ
            con.close()

    def read(self, topic):
        parse = PARSERS.get(self.topics.get(topic))
        if parse is None:
            raise KeyError('topic %s (%s) not supported' % (topic, self.topics.get(topic)))
        for db in self.dbs:
            con = sqlite3.connect(db)
            row = con.execute('SELECT id FROM topics WHERE name = ?', (topic,)).fetchone()
            if row is None:
                con.close()
                continue
            for t, data in con.execute('SELECT timestamp, data FROM messages WHERE topic_id = ? '
                                       'ORDER BY timestamp', (row[0],)):
                try:
                    yield t * 1e-9, parse(_Cdr(bytes(data)))
                except (struct.error, ValueError):
                    continue          # a cut-off message at the end of a copied bag
            con.close()
