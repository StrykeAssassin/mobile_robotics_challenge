#!/usr/bin/env python3
"""Measure how the car answers /cmd_vel: delay to move, speed, roll after a stop, and REVERSE.

Runs on the car (Foxy, Python 3.8) next to car_control and the ZED (needs /zed/zed_node/odom).
Press O first (autonomous mode), keep everyone's hands off the car, and leave 2 m clear in the
direction it will move. Every pattern ends with zero speed; Ctrl+C also sends zero.

    python3 tools/response_test.py reverse        # 3 s of reverse from standstill
    python3 tools/response_test.py reverse_tap    # reverse, neutral, reverse (ESCs that brake first)
    python3 tools/response_test.py forward_stop   # 2.5 s forward, then stop: how far it rolls
    python3 tools/response_test.py reverse --speed -0.5
    python3 tools/response_test.py reverse --secs 0.6   # one reverse as long as reverse_time

It prints the delay from the command to the first motion, the top speed, and how far the car
moved during and after the command (along its heading: + forward, - backward).
"""
import argparse
import math
import sys
import time

import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.qos import qos_profile_sensor_data

PATTERNS = {   # (seconds, linear.x as a multiple of --speed; the sign gives the direction)
    'reverse': [(1.0, 0.0), (3.0, -1.0), (2.5, 0.0)],
    'reverse_tap': [(1.0, 0.0), (0.3, -1.0), (0.6, 0.0), (3.0, -1.0), (2.5, 0.0)],
    'forward_stop': [(1.0, 0.0), (2.5, 1.0), (3.0, 0.0)],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('pattern', choices=sorted(PATTERNS))
    ap.add_argument('--speed', type=float, default=0.3, help='|linear.x| used (W3 manual: 0.1-0.6 = slow)')
    ap.add_argument('--cmd', default='/cmd_vel')
    ap.add_argument('--odom', default='/zed/zed_node/odom')
    ap.add_argument('--secs', type=float, default=None,
                    help="'reverse' only: reverse for this long instead of 3 s (try car.yaml reverse_time)")
    a = ap.parse_args()
    pattern = PATTERNS[a.pattern]
    if a.secs is not None and a.pattern == 'reverse':
        pattern = [(1.0, 0.0), (a.secs, -1.0), (2.5, 0.0)]
    rclpy.init()
    node = rclpy.create_node('response_test')
    pub = node.create_publisher(Twist, a.cmd, 10)
    od = []

    def on_odom(m):
        q = m.pose.pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        od.append((time.time(), m.pose.pose.position.x, m.pose.pose.position.y, yaw))

    node.create_subscription(Odometry, a.odom, on_odom, qos_profile_sensor_data)
    t_end = time.time() + 3.0
    while not od and time.time() < t_end:
        rclpy.spin_once(node, timeout_sec=0.1)
    if not od:
        print('no odometry on %s: start the ZED first' % a.odom)
        return 1
    plan, t0, cmds = [], time.time(), []
    t = t0
    for dur, f in pattern:
        plan.append((t, t + dur, f * abs(a.speed)))
        t += dur
    try:
        while time.time() < plan[-1][1]:
            now = time.time()
            x = next((v for s, e, v in plan if s <= now < e), 0.0)
            msg = Twist()
            msg.linear.x = float(x)
            pub.publish(msg)
            cmds.append((now, x))
            rclpy.spin_once(node, timeout_sec=0.1)
    finally:
        for _ in range(5):
            pub.publish(Twist())
            time.sleep(0.05)
    node.destroy_node()
    rclpy.shutdown()
    # analysis: speed along the starting heading
    ox, oy, yaw0 = od[0][1], od[0][2], od[0][3]
    along = [(tt - t0, (x - ox) * math.cos(yaw0) + (y - oy) * math.sin(yaw0)) for tt, x, y, _ in od if tt >= t0]
    if len(along) < 5:
        print('too little odometry during the test')
        return 1
    vel = [(along[i][0], (along[i][1] - along[i - 3][1]) / max(1e-3, along[i][0] - along[i - 3][0]))
           for i in range(3, len(along))]
    print('pattern %s, |linear.x| %.2f' % (a.pattern, abs(a.speed)))
    for s, e, v in plan:
        if v == 0.0:
            continue
        seg = [p for p in vel if s - t0 <= p[0] <= e - t0 + 2.0]
        moving = [p for p in seg if abs(p[1]) > 0.05 and math.copysign(1, p[1]) == math.copysign(1, v)]
        d_start = next((d for tt, d in along if tt >= s - t0), 0.0)
        d_end = next((d for tt, d in along if tt >= e - t0), along[-1][1])
        print('  command %+.2f for %.1f s: first motion after %s, top speed %.2f m/s, moved %+.2f m'
              % (v, e - s, ('%.2f s' % (moving[0][0] - (s - t0))) if moving else 'NEVER',
                 max([abs(p[1]) for p in seg] or [0.0]), d_end - d_start))
        after = [d for tt, d in along if tt >= e - t0]
        if after:
            print('    after the command stopped it rolled %+.2f m more' % (after[-1] - d_end))
    print('  total: %+.2f m along the start heading (+ forward, - backward)' % along[-1][1])
    return 0


if __name__ == '__main__':
    sys.exit(main())
