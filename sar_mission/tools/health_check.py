#!/usr/bin/env python3
"""Ten-second health check of a running car (run it over SSH while car.launch.py is up).

    python3 ~/mobile_robotics_challenge/sar_mission/tools/health_check.py          # 10 s
    python3 ~/mobile_robotics_challenge/sar_mission/tools/health_check.py --secs 20

Prints, for the topics the driving depends on: messages per second, the longest gap, and what is in
them (image size, how many scan beams see something, how many card detections carry a class, the
driver's states). Then the processes using the most CPU and the ZED's publishing scale.
Why: on 2 Dec it took a bag, the ROS logs and a video to find out that the depth scan ran at 4.6/s
instead of 10, the card detector at one frame every 6.7 s, and the camera images at 320 x 180.
"""
import argparse
import collections
import json
import subprocess
import time

import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, Imu, LaserScan
from std_msgs.msg import Int32, String

# topic, type, what it should do (Hz to call it OK, Hz below which it is BAD)
TOPICS = [
    ('/sar/scan', LaserScan, 7.0, 4.0),
    ('/sar/floor', String, 7.0, 4.0),
    ('/zed/zed_node/depth/depth_registered', Image, 10.0, 5.0),
    ('/zed/zed_node/rgb/image_rect_color', Image, 10.0, 5.0),
    ('/zed/zed_node/odom', Odometry, 10.0, 5.0),
    ('/sar/odom', Odometry, 10.0, 5.0),
    ('/zed/zed_node/imu/data', Imu, 100.0, 50.0),
    ('/sar/detections', String, 1.0, 0.3),
    ('/sar/driver_status', String, 5.0, 2.0),
    ('/cmd_vel', Twist, 5.0, 2.0),
    ('/micro_ros_arduino_subscriber', Int32, 5.0, 2.0),   # what reaches the Arduino (hand or autonomous)
]


class Check(Node):
    def __init__(self):
        super().__init__('health_check')
        self.t = collections.defaultdict(list)
        self.info = collections.defaultdict(collections.Counter)
        self.size = {}
        for name, typ, _, _ in TOPICS:
            # best effort receives from both best-effort and reliable publishers
            self.create_subscription(typ, name, lambda m, n=name: self.on_msg(n, m), qos_profile_sensor_data)

    def on_msg(self, name, m):
        self.t[name].append(time.time())
        c = self.info[name]
        if isinstance(m, Image):
            self.size[name] = '%d x %d %s' % (m.width, m.height, m.encoding)
        elif isinstance(m, LaserScan):
            hit = sum(1 for r in m.ranges if r < 1e6)
            c['beams'] += len(m.ranges)
            c['seeing'] += hit
            c['at_1.20'] += sum(1 for r in m.ranges if abs(r - 1.2) < 0.005)
        elif name == '/sar/floor':
            try:
                d = json.loads(m.data)
                c['imu_tilt' if d.get('imu_tilt') else 'fixed_plane'] += 1
            except ValueError:
                pass
        elif name == '/sar/detections':
            try:
                d = json.loads(m.data)
            except ValueError:
                return
            for it in d.get('items', []):
                src = it.get('source', 'detector')
                c['classified' if it.get('probs') or it.get('label') else 'position only (%s)' % src] += 1
        elif name == '/micro_ros_arduino_subscriber':
            c['steer %d throttle %d' % (m.data // 1000, m.data % 1000)] += 1
        elif name == '/sar/driver_status':
            c[m.data.split(' ')[0].split(':')[0]] += 1


def verdict(hz, ok, bad):
    return 'OK' if hz >= ok else ('BAD' if hz < bad else 'SLOW')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--secs', type=float, default=10.0)
    a = ap.parse_args()
    rclpy.init()
    node = Check()
    end = time.time() + a.secs
    while time.time() < end:
        rclpy.spin_once(node, timeout_sec=0.05)
    print('\n%-40s %6s %8s  %-5s %s' % ('topic', 'per s', 'max gap', '', 'contents'))
    for name, _, ok, bad in TOPICS:
        ts = node.t.get(name, [])
        hz = len(ts) / a.secs
        gap = max([b - a2 for a2, b in zip(ts[:-1], ts[1:])] or [float('nan')])
        extra = node.size.get(name, '')
        c = node.info.get(name)
        if c:
            if 'beams' in c:
                extra = 'beams seeing something %.0f%%, at exactly 1.20 m (missing depth) %.0f%%' % (
                    100.0 * c['seeing'] / max(c['beams'], 1), 100.0 * c['at_1.20'] / max(c['beams'], 1))
            else:
                extra = (extra + ' ' if extra else '') + ', '.join('%s %d' % kv for kv in c.most_common())
        gap_txt = '%7.2fs' % gap if len(ts) > 1 else '%8s' % '-'
        print('%-40s %6.1f %s  %-5s %s' % (name, hz, gap_txt, verdict(hz, ok, bad) if ts else 'NONE', extra))
    print('\nbusiest processes (% of one core):')
    try:
        out = subprocess.run(['ps', '-eo', 'pcpu,rss,args', '--sort=-pcpu'], stdout=subprocess.PIPE,
                             universal_newlines=True, timeout=5).stdout.splitlines()
        for line in out[:10]:
            print('  ' + line[:150])
    except Exception as e:   # noqa: BLE001
        print('  (ps failed: %s)' % e)
    print('\nZED publishing scale (2.0 = 640 x 360 colour/depth; 4.0 = 320 x 180, too small for cards):')
    try:
        out = subprocess.run(['ros2', 'param', 'get', '/zed/zed_node', 'general.pub_downscale_factor'],
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True, timeout=15)
        print('  ' + out.stdout.strip())
    except Exception as e:   # noqa: BLE001
        print('  (could not ask the ZED node: %s)' % e)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
