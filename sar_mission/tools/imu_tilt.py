#!/usr/bin/env python3
"""Camera tilt from the ZED2 IMU (gravity), in the sign convention depth_scan uses.

Car standing still on the floor it will drive on, ZED running:
    python3 tools/imu_tilt.py            # print pitch/roll
    python3 tools/imu_tilt.py --write    # also write them into config/car.yaml (then rebuild)

camera_pitch_deg: NEGATIVE = nose UP (same sign as /sar/floor pitch_deg, REP-103)
camera_roll_deg:  POSITIVE = right side DOWN
The ZED IMU frame is x forward, y left, z up and aligned with the left camera to < 1 deg.
"""
import argparse
import math
import os
import re
import sys
import time

import rclpy
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Imu

DEFAULT_YAML = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'config', 'car.yaml')


def tilt_from_accel(ax, ay, az):
    """Accelerometer at rest (reads +g along world up) -> (pitch_deg, roll_deg) as described above."""
    g = math.sqrt(ax * ax + ay * ay + az * az)
    pitch = -math.degrees(math.asin(max(-1.0, min(1.0, ax / g))))
    roll = math.degrees(math.atan2(ay, az))
    return pitch, roll


def write_yaml(path, pitch, roll):
    with open(path) as f:
        text = f.read()
    new, n1 = re.subn(r'(camera_pitch_deg:\s*)[-+0-9.]+', r'\g<1>%.1f' % pitch, text)
    new, n2 = re.subn(r'(camera_roll_deg:\s*)[-+0-9.]+', r'\g<1>%.1f' % roll, new)
    if n1 != 1 or n2 != 1:
        print('NOT WRITTEN: expected one camera_pitch_deg and one camera_roll_deg line in %s' % path)
        return False
    with open(path, 'w') as f:
        f.write(new)
    print('written to %s -> now rebuild: cd ~/ros2_ws && colcon build --packages-select sar_mission' % path)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--topic', default='/zed/zed_node/imu/data')
    ap.add_argument('--secs', type=float, default=3.0)
    ap.add_argument('--write', nargs='?', const=DEFAULT_YAML, default=None, help='car.yaml to update')
    a = ap.parse_args()

    rclpy.init()
    node = rclpy.create_node('imu_tilt')
    acc, frame = [], ['?']

    def cb(m):
        frame[0] = m.header.frame_id
        acc.append((m.linear_acceleration.x, m.linear_acceleration.y, m.linear_acceleration.z))

    node.create_subscription(Imu, a.topic, cb, qos_profile_sensor_data)
    t_end = time.time() + a.secs
    while time.time() < t_end:
        rclpy.spin_once(node, timeout_sec=0.1)
    node.destroy_node()
    rclpy.shutdown()

    if len(acc) < 10:
        print('only %d IMU messages on %s: is the ZED running?' % (len(acc), a.topic))
        return 1
    n = float(len(acc))
    ax, ay, az = (sum(v[i] for v in acc) / n for i in range(3))
    sd = math.sqrt(sum((v[0] - ax) ** 2 + (v[1] - ay) ** 2 + (v[2] - az) ** 2 for v in acc) / n)
    g = math.sqrt(ax * ax + ay * ay + az * az)
    pitch, roll = tilt_from_accel(ax, ay, az)
    print('%d msgs, frame %s, accel mean x %.3f y %.3f z %.3f  |a| %.2f  noise %.3f m/s^2'
          % (len(acc), frame[0], ax, ay, az, g, sd))
    if abs(g - 9.81) > 0.4 or sd > 0.3 or az < 8.0:
        print('WARNING: car not still, or IMU axes not x-forward/z-up: do not trust this reading')
    print('camera nose %s %.1f deg, %s side down %.1f deg'
          % ('UP' if pitch < 0 else 'DOWN', abs(pitch), 'right' if roll > 0 else 'left', abs(roll)))
    print('camera_pitch_deg: %.1f' % pitch)
    print('camera_roll_deg: %.1f' % roll)
    if a.write:
        write_yaml(os.path.abspath(os.path.expanduser(a.write)), pitch, roll)
    return 0


if __name__ == '__main__':
    sys.exit(main())
