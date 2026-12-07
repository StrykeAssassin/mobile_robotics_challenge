"""depth_scan: ZED depth image -> floor plane -> obstacle pseudo-LaserScan (the car has no LiDAR).

Subscribes: depth image (32FC1 metres or 16UC1 mm) + its camera_info
Publishes:  /sar/scan (LaserScan, REP-103: positive angles = LEFT, frame `scan_frame`)
            /sar/floor (String JSON: plane n.p + d = 0 in the depth optical frame, inlier fraction)

Why not just pointcloud_to_laserscan? It slices at a FIXED height, so when the car pitches under
braking the far floor becomes a wall of obstacles, and low things (flat boxes, cone bases) are
either missed or the floor creeps in. Here the floor is re-fitted every frame and the obstacle
height threshold grows with range. Missing depth close in front (glossy mats, glare) is reported
as an obstacle at `unknown_range`, not as free space.
"""
import math

import numpy as np
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image, Imu, LaserScan
from std_msgs.msg import String

from ..core.floor import (TiltBuffer, depth_to_points, fit_floor, fixed_floor_plane, missing_depth_fraction,
                          plane_support, pseudo_scan, tilt_from_quaternion)
from ..core.stamps import ClockStep
from . import ros_utils as U


class DepthScan(Node):
    def __init__(self):
        super().__init__('depth_scan')
        self.step = int(U.param(self, 'pixel_step', 4))
        self.cam_height = float(U.param(self, 'camera_height', 0.25))   # MEASURE on day 1
        self.n_bins = int(U.param(self, 'n_bins', 110))
        self.fov = float(U.param(self, 'fov_deg', 110.0))
        self.hmin0 = float(U.param(self, 'min_height', 0.03))
        self.hmin_slope = float(U.param(self, 'min_height_per_m', 0.01))
        self.hmax = float(U.param(self, 'max_height', 0.8))
        self.range_max = float(U.param(self, 'range_max', 6.0))
        self.unknown_frac = float(U.param(self, 'unknown_fraction', 0.4))
        self.unknown_range = float(U.param(self, 'unknown_range', 1.2))
        self.unknown_near_min = float(U.param(self, 'unknown_near_min', 0.4))
        self.scan_frame = U.param(self, 'scan_frame', 'zed_left_camera_frame')
        self.min_period = 1.0 / float(U.param(self, 'max_rate', 10.0))
        self.ema = float(U.param(self, 'floor_smoothing', 0.5))
        # "fixed": floor from camera_height + camera_pitch_deg/roll_deg (tools/imu_tilt.py); "fit": RANSAC
        self.floor_mode = str(U.param(self, 'floor_mode', 'fit')).lower()
        self.pitch = float(U.param(self, 'camera_pitch_deg', 0.0))
        self.roll = float(U.param(self, 'camera_roll_deg', 0.0))
        self.K = None
        self.plane = None
        if self.floor_mode == 'fixed':
            self.plane = fixed_floor_plane(self.cam_height, self.pitch, self.roll)
        # floor_from_imu: with floor_mode fixed, tilt the plane by the IMU's pitch/roll at each frame
        self.tilt = None
        self.imu_used = 0
        self.imu_missed = 0
        if self.floor_mode == 'fixed' and bool(U.param(self, 'floor_from_imu', True)):
            self.tilt = TiltBuffer()
            self.imu_clock = ClockStep()       # 7 Dec: the IMU stamps can step up to ~1 s ahead mid-run
            self.create_subscription(Imu, U.param(self, 'imu_topic', '/zed/zed_node/imu/data'), self.on_imu,
                                     U.SENSOR_QOS)
        self.last = 0.0
        self.fail = 0
        self.rng = np.random.RandomState(0)
        self.create_subscription(CameraInfo, U.param(self, 'camera_info_topic', '/zed/zed_node/depth/camera_info'),
                                 self.on_info, U.SENSOR_QOS)
        self.create_subscription(Image, U.param(self, 'depth_topic', '/zed/zed_node/depth/depth_registered'),
                                 self.on_depth, U.SENSOR_QOS)
        self.scan_pub = self.create_publisher(LaserScan, '/sar/scan', U.SENSOR_QOS)
        self.floor_pub = self.create_publisher(String, '/sar/floor', U.RELIABLE_QOS)
        self.get_logger().info('depth_scan ready: floor_mode %s%s, camera height %.2f m, pitch %.1f deg, roll %.1f deg'
                               % (self.floor_mode, ' + IMU tilt' if self.tilt is not None else '',
                                  self.cam_height, self.pitch, self.roll))

    def on_info(self, msg):
        self.K = U.intrinsics(msg)

    def on_imu(self, msg):
        q = msg.orientation
        p, r = tilt_from_quaternion(q.x, q.y, q.z, q.w)
        self.tilt.add(self.imu_clock(msg.header.stamp.sec + 1e-9 * msg.header.stamp.nanosec, U.now_sec(self)), p, r)

    def on_depth(self, msg):
        now = U.now_sec(self)
        if self.K is None or now - self.last < self.min_period:
            return
        self.last = now
        depth = U.image_to_numpy(msg)
        fx, fy, cx, cy = self.K
        pts, _, missing, grid_uv = depth_to_points(depth, fx, fy, cx, cy, self.step, self.range_max)
        fit = None if self.floor_mode == 'fixed' else fit_floor(pts, cam_height=self.cam_height, rng=self.rng)
        imu_tilt = False
        if self.floor_mode == 'fixed':
            if self.tilt is not None:
                tr = self.tilt.at(msg.header.stamp.sec + 1e-9 * msg.header.stamp.nanosec, (self.pitch, self.roll))
                if tr is not None:
                    self.plane = fixed_floor_plane(self.cam_height, tr[0], tr[1])
                    self.imu_used += 1
                    imu_tilt = True
                else:
                    self.plane = fixed_floor_plane(self.cam_height, self.pitch, self.roll)
                    self.imu_missed += 1
                    if self.imu_missed in (20, 200):
                        self.get_logger().warn('floor_from_imu: no IMU tilt for %d frames (using the fixed plane)'
                                               % self.imu_missed)
            frac = plane_support(pts, *self.plane)
        elif fit is not None:
            n, d, frac = fit
            if self.plane is None:
                self.plane = (n, d)
            else:
                pn, pd = self.plane
                n = self.ema * n + (1 - self.ema) * pn
                n /= np.linalg.norm(n)
                self.plane = (n, self.ema * d + (1 - self.ema) * pd)
            self.fail = 0
        else:
            self.fail += 1
            frac = 0.0
            if self.plane is None:
                self.plane = (np.array([0.0, -1.0, 0.0]), self.cam_height)
            if self.fail in (10, 100):
                self.get_logger().warn('floor fit failing (%d frames): using the last good plane' % self.fail)
        n, d = self.plane
        amin, inc, ranges = pseudo_scan(pts, n, d, self.n_bins, self.fov, self.hmin0, self.hmin_slope,
                                        self.hmax, range_max=self.range_max)
        holes = missing_depth_fraction(missing, grid_uv, fx, cx, cy, fy, self.cam_height,
                                       n_bins=self.n_bins, fov_deg=self.fov, plane=self.plane,
                                       near_min=self.unknown_near_min)
        ranges = np.where((holes > self.unknown_frac) & ~(ranges < self.unknown_range), self.unknown_range, ranges)

        scan = LaserScan()
        scan.header.stamp = msg.header.stamp
        scan.header.frame_id = self.scan_frame
        scan.angle_min = float(amin + inc / 2.0)               # centre of the first bin
        scan.angle_max = float(amin + inc * (self.n_bins - 0.5))
        scan.angle_increment = float(inc)
        scan.range_min = 0.1
        scan.range_max = float(self.range_max)
        scan.ranges = [float(r) if np.isfinite(r) else float('inf') for r in ranges]
        self.scan_pub.publish(scan)
        self.floor_pub.publish(U.json_msg({'frame': msg.header.frame_id, 'mode': self.floor_mode,
                                           'n': [float(v) for v in n],
                                           'd': float(d), 'inliers': float(frac), 'imu_tilt': imu_tilt,
                                           'pitch_deg': math.degrees(math.asin(max(-1.0, min(1.0, -n[2]))))}))


def main(args=None):
    U.spin(DepthScan, args)


if __name__ == '__main__':
    main()
