"""run_recorder: a colour + depth frame every `period` s of the run, with the car's pose (8 Dec).

The bags hold no images, so the camera side (depth scan settings, card reading, the zone tape colours)
could not be tuned offline. This saves, into out_dir (car.launch.py: ~/run_logs/<bag name>/frames):
  NNNNN_rgb.jpg     colour image as published (640 x 360 at downscale 2), JPEG quality 90
  NNNNN_depth.png   depth in millimetres, 16-bit PNG (0 = no depth)
  index.csv         n, image stamp, /sar/odom x y yaw (corrected), ZED odom x y yaw (raw)
  camera_info.json  intrinsics of the depth and colour images (once)
To stay cheap on the Jetson it does NOT subscribe to the images all the time (every message would be
deserialised): every `period` it subscribes, takes one colour and one depth frame, and unsubscribes.
"""
import json
import os

import numpy as np
from nav_msgs.msg import Odometry
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image

from . import ros_utils as U


class RunRecorder(Node):
    def __init__(self):
        super().__init__('run_recorder')
        self.out = os.path.expanduser(U.param(self, 'out_dir', '~/run_logs/frames'))
        os.makedirs(self.out, exist_ok=True)
        self.period = float(U.param(self, 'period', 1.0))
        self.rgb_topic = U.param(self, 'rgb_topic', '/zed/zed_node/rgb/image_rect_color')
        self.depth_topic = U.param(self, 'depth_topic', '/zed/zed_node/depth/depth_registered')
        self.jpeg_quality = int(U.param(self, 'jpeg_quality', 90))
        self.max_frames = int(U.param(self, 'max_frames', 3000))        # ~1 GB at most
        self.n = 0
        self.subs = []
        self.got = {}
        self.t_sub = 0.0
        self.pose = None
        self.raw = None
        self.info = {}
        self.index = open(os.path.join(self.out, 'index.csv'), 'a')
        if self.index.tell() == 0:
            self.index.write('n,stamp,x,y,yaw,raw_x,raw_y,raw_yaw\n')
        self.create_subscription(Odometry, '/sar/odom', self.on_pose, U.SENSOR_QOS)
        self.create_subscription(Odometry, '/zed/zed_node/odom', self.on_raw, U.SENSOR_QOS)
        for topic, key in (('/zed/zed_node/depth/camera_info', 'depth'), ('/zed/zed_node/rgb/camera_info', 'rgb')):
            self.subs_info = self.create_subscription(CameraInfo, topic, lambda m, k=key: self.on_info(k, m),
                                                      U.SENSOR_QOS)
        self.create_timer(self.period, self.tick)
        self.create_timer(0.1, self.check)
        self.get_logger().info('saving a colour + depth frame every %.1f s to %s' % (self.period, self.out))

    def on_pose(self, msg):
        p, _ = U.pose_from_odom(msg)
        self.pose = p

    def on_raw(self, msg):
        p, _ = U.pose_from_odom(msg)
        self.raw = p

    def on_info(self, key, msg):
        if key in self.info:
            return
        self.info[key] = {'width': msg.width, 'height': msg.height, 'k': list(msg.k), 'd': list(msg.d),
                          'frame_id': msg.header.frame_id}
        with open(os.path.join(self.out, 'camera_info.json'), 'w') as f:
            json.dump(self.info, f, indent=1)

    def tick(self):
        if self.subs or self.n >= self.max_frames:
            return
        self.got = {}
        self.t_sub = U.now_sec(self)
        self.subs = [self.create_subscription(Image, self.rgb_topic, lambda m: self.on_image('rgb', m), U.SENSOR_QOS),
                     self.create_subscription(Image, self.depth_topic, lambda m: self.on_image('depth', m),
                                              U.SENSOR_QOS)]

    def on_image(self, key, msg):
        if key not in self.got:
            self.got[key] = msg

    def check(self):
        if not self.subs:
            return
        if len(self.got) == 2 or U.now_sec(self) - self.t_sub > 0.8:
            for s in self.subs:
                self.destroy_subscription(s)
            self.subs = []
            if len(self.got) == 2:
                try:
                    self.save(self.got['rgb'], self.got['depth'])
                except Exception as e:   # noqa: BLE001 - never take the run down for a frame
                    self.get_logger().warn('frame not saved: %s' % e)

    def save(self, rgb, depth):
        import cv2
        n = self.n
        bgr = U.image_to_numpy(rgb)
        if bgr.ndim == 3 and bgr.shape[2] == 4:
            bgr = bgr[:, :, :3]
        cv2.imwrite(os.path.join(self.out, '%05d_rgb.jpg' % n), np.ascontiguousarray(bgr),
                    [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality])
        d = U.image_to_numpy(depth)
        if d.dtype != np.uint16:
            d = np.nan_to_num(np.asarray(d, dtype=np.float32) * 1000.0, nan=0.0, posinf=0.0, neginf=0.0)
            d = np.clip(d, 0, 65535).astype(np.uint16)
        cv2.imwrite(os.path.join(self.out, '%05d_depth.png' % n), d)
        st = rgb.header.stamp
        p, r = self.pose, self.raw
        self.index.write('%d,%.3f,%s,%s\n' % (n, st.sec + 1e-9 * st.nanosec,
                                              '%.3f,%.3f,%.4f' % (p.x, p.y, p.yaw) if p else ',,',
                                              '%.3f,%.3f,%.4f' % (r.x, r.y, r.yaw) if r else ',,'))
        self.index.flush()
        self.n += 1


def main(args=None):
    U.spin(RunRecorder, args)


if __name__ == '__main__':
    main()
