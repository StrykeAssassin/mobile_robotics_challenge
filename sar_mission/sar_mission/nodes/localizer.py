"""localizer: keeps the robot's position honest: ZED tracking jumps out, and (known-map mode) drift
corrected against the saved course map.

Subscribes: raw odometry (ZED, raw_odom_topic), the ZED IMU (imu_topic), /sar/scan (depth pseudo-scan)
Publishes:  /sar/odom          corrected odometry, frame `map_frame` (default sar_map)
            /sar/tracking_ok   Bool: False while the ZED tracking looks wrong (a jump the gyro didn't
                               see, or a height change on the flat floor). Mapper and planner skip
                               scans meanwhile; the pose is dead-reckoned on the gyro (core/tracking_check).
            TF odom -> sar_map  the correction, so every TF lookup in sar_map stays consistent
            /sar/loc_status    JSON: tracking / holding, particle spread, fraction of the scan the
                               map explains, current correction

All other nodes run in the sar_map frame when known-map mode is on (car.launch.py sets
odom_frame:=sar_map and odom_topic:=/sar/odom for them). sar_map starts identical to the ZED odom
frame (the start pose) and only differs by the slowly changing drift correction, so nothing else in
the stack has to know a map exists.

The particle filter is core/localizer.py. It holds the correction (dead reckoning on the ZED) while
the scan doesn't match the map well, e.g. right after a big change in the course.
"""
from collections import deque
import json
import math

from geometry_msgs.msg import TransformStamped
import numpy as np
from nav_msgs.msg import Odometry
from rclpy.node import Node
from sensor_msgs.msg import Imu, LaserScan
from std_msgs.msg import Bool, Int32, String
import tf2_ros

from ..core.geometry import Pose2D, quat_from_yaw
from ..core.localizer import (LocalizerParams, MapLocalizer, compose, find_start_corner, fit_start_pose, inverse,
                              relative, start_corner_scores)
from ..core.scan_utils import Scan
from ..core.stamps import ClockStep
from ..core.tracking_check import OdomGuard, TrackingCheck, expected_wall_side, wall_side
from ..core.zone_landmarks import ZoneOutlines
from . import ros_utils as U


class Localizer(Node):
    def __init__(self):
        super().__init__('localizer')
        self.odom_frame = U.param(self, 'raw_odom_frame', 'odom')
        self.map_frame = U.param(self, 'map_frame', 'sar_map')
        self.scan_frame = U.param(self, 'scan_frame', '')
        self.sensor_offset = float(U.param(self, 'sensor_offset', 0.2))
        self.arena = U.arena_from_params(self)
        self.prior = U.prior_from_params(self, self.arena)
        if self.prior is None and bool(U.param(self, 'court_walls', False)):
            # no obstacle map: correct drift against the court's four walls
            from ..core.prior_map import PriorMap
            self.prior = PriorMap.court((self.arena.size_x, self.arena.size_y))
            self.get_logger().info('no prior_map: localizing against the court walls (%.2f x %.2f m)'
                                   % (self.arena.size_x, self.arena.size_y))
        self.corner = str(U.param(self, 'start_corner', 'SW')).upper()
        # start_corner:=auto: the corner is found on the map (fit_start), so no wall-side check
        self.auto_corner = self.corner == 'AUTO'
        if self.auto_corner:
            self.corner = 'SW'
        self.marks = U.start_marks(self, U.course_from_params(self))
        self.expect_side = None if self.auto_corner else \
            expected_wall_side(self.corner, U.param(self, 'start_heading', 'edge'))
        self.found_corner = None
        self.published = None
        self.start_checks = []
        self.corner_scores = []
        course = U.course_from_params(self)
        self.corner_colour = dict((course or {}).get('corner_colours') or {})
        # 8 Dec: the corner zones' tape squares, seen by exit_detector (/sar/mat_points), as landmarks
        self.zone_landmarks = bool(U.param(self, 'zone_landmarks', False))
        zone_colours = set(str(c).lower() for c in U.param(self, 'zone_colours', ['yellow', 'blue', 'green']))
        sizes = (course or {}).get('exit_sizes') or {}
        exits = dict((c, tuple(xy) + tuple(sizes.get(c, ()))) for c, xy in ((course or {}).get('exits') or {}).items())
        self.zones = ZoneOutlines.from_exits(exits,
                                             size=float(U.param(self, 'zone_size', 1.5)), colours=zone_colours)
        self.zone_kw = dict(sigma=float(U.param(self, 'zone_sigma', 0.08)),
                            gate=float(U.param(self, 'zone_gate', 0.6)),
                            min_points=int(U.param(self, 'zone_min_points', 15)),
                            min_on=float(U.param(self, 'zone_min_on', 0.5)))
        self.raw_hist = deque(maxlen=60)          # (stamp, raw pose): ~4 s of ZED odometry
        self.zone_logged = {}
        names = ['n_particles', 'init_xy_std', 'sigma_hit', 'z_hit', 'max_range', 'beam_step', 'temperature',
                 'max_step', 'max_spread', 'min_explained', 'jump_threshold', 'jump_speed', 'update_dist',
                 'keep_inside', 'inside_particles', 'inside_margin']
        d = LocalizerParams()
        kw = dict((n, type(getattr(d, n))(U.param(self, n, getattr(d, n)))) for n in names)
        # angles in degrees in car.yaml
        for n in ('update_angle', 'max_turn'):
            kw[n] = math.radians(float(U.param(self, n + '_deg', math.degrees(getattr(d, n)))))
        self.enabled = self.prior is not None
        self.loc = MapLocalizer(self.prior, self.arena, LocalizerParams(**kw)) if self.enabled else None
        self.guard = None
        if bool(U.param(self, 'odom_guard', True)):
            chk = TrackingCheck(window=float(U.param(self, 'guard_window', 1.0)),
                                yaw_tol_deg=float(U.param(self, 'guard_yaw_tol_deg', 3.0)),
                                z_tol=float(U.param(self, 'guard_z_tol', 0.10)),
                                hold=float(U.param(self, 'guard_hold', 2.0)))
            self.guard = OdomGuard(Pose2D, chk, v_max=float(U.param(self, 'guard_v_max', 0.6)),
                                   still_tol=float(U.param(self, 'guard_still_tol', 0.25)))
            self.imu_clock = ClockStep()
            self.imu_steps_logged = 0
            self.create_subscription(Imu, U.param(self, 'imu_topic', '/zed/zed_node/imu/data'), self.on_imu,
                                     U.SENSOR_QOS)
            # 10 Dec: what reaches the motors (steering*1000 + throttle, hand or autonomous). While the
            # tracking is jumping and the motors are on stop, the guard holds the position.
            self.stop_throttle = int(U.param(self, 'stop_throttle', 100))
            self.roll_time = float(U.param(self, 'guard_roll_time', 0.7))   # it rolls on after a stop
            self.motor_seen = None                # wall time of the last motor command
            self.motor_go = None                  # wall time of the last command that wasn't stop
            self.create_subscription(Int32, U.param(self, 'motor_topic', '/micro_ros_arduino_subscriber'),
                                     self.on_motor, U.SENSOR_QOS)
        self.ok_pub = self.create_publisher(Bool, '/sar/tracking_ok', U.RELIABLE_QOS)
        self.was_ok = True
        if not self.enabled:
            self.get_logger().info('no prior_map: /sar/odom = ZED odometry %s'
                                   % ('with tracking jumps removed' if self.guard else 'unchanged'))
        self.raw = None
        self.raw_zed = None
        self.offset = None
        # start fit (6 Dec): while the car stands still, find where the scans put it near the start mark and
        # start the localizer there. 4 Dec, every SW start: the scans fitted ~0.2 m nearer the south wall and
        # ~0.15 m further back than the mark, and the correction then pulled the pose 0.2 m sideways in the
        # first 2 s of driving. Replayed on the 4 Dec bags: that pull drops from 0.08-0.20 m to 0.01-0.06 m.
        self.start_fit = bool(U.param(self, 'start_fit', True))
        self.fit_scans = int(U.param(self, 'start_fit_scans', 12))
        self.fit_min = float(U.param(self, 'start_fit_min', 0.6))      # fraction of beams on the map at the fit
        self.fit_gain = float(U.param(self, 'start_fit_gain', 0.1))    # ... and this much better than the mark
        self.fit_range = float(U.param(self, 'start_fit_range', 0.45))  # m searched round the mark
        # start_fit_apply false (7 Dec): the car is squared on a known mark (the zone's inner corner), so the
        # run starts exactly on the course file's mark; the fit is only a check, logged
        self.fit_apply = bool(U.param(self, 'start_fit_apply', True))
        self.fit_buf = []
        self.fit_n = 0
        self.fit_pose = None
        # map_correction false: drive on the (guarded) ZED odometry from the fitted start, no scan matching
        self.map_correction = bool(U.param(self, 'map_correction', True))
        # scan matching while driving only when the start fit was poor: at or above this fraction of beams
        # on the map at the start, the run goes on the (guarded) ZED odometry from the fitted start pose
        # (0 = always correct while driving; map_correction false = never)
        self.moving_fit_threshold = float(U.param(self, 'moving_fit_threshold', 0.8))
        self.fit_frac = None
        self.moving_mode_logged = False
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)
        self.tf_pub = tf2_ros.TransformBroadcaster(self)
        self.odom_pub = self.create_publisher(Odometry, '/sar/odom', U.SENSOR_QOS)
        self.status_pub = self.create_publisher(String, '/sar/loc_status', U.RELIABLE_QOS)
        self.corner_pub = self.create_publisher(String, '/sar/start_corner', U.LATCHED_QOS)
        if not self.auto_corner:
            self.publish_corner(self.corner, True, 'start_corner:=%s' % self.corner)
        self.create_subscription(Odometry, U.param(self, 'raw_odom_topic', '/zed/zed_node/odom'),
                                 self.on_odom, U.SENSOR_QOS)
        self.create_subscription(LaserScan, U.param(self, 'scan_topic', '/sar/scan'), self.on_scan, U.SENSOR_QOS)
        if self.zone_landmarks and self.enabled:
            self.create_subscription(String, '/sar/mat_points', self.on_mat_points, U.RELIABLE_QOS)
            self.get_logger().info('zone landmarks on: %s' % ', '.join(sorted(self.zones.zones)))
        self.create_timer(1.0, self.publish_status)
        self.get_logger().info('localizer ready (start %s)' % self.arena.start)

    def on_imu(self, msg):
        # the IMU's stamps can step up to ~1 s ahead of the odometry's mid-run (7 Dec): take the step out
        t = self.imu_clock(msg.header.stamp.sec + 1e-9 * msg.header.stamp.nanosec, U.now_sec(self))
        if self.imu_clock.steps != self.imu_steps_logged:
            self.imu_steps_logged = self.imu_clock.steps
            self.get_logger().warn('IMU stamps stepped: now %.2f s off the odometry clock, corrected'
                                   % self.imu_clock.correction)
        self.guard.add_gyro(t, msg.angular_velocity.z)

    def on_motor(self, msg):
        now = U.now_sec(self)
        self.motor_seen = now
        if int(msg.data) % 1000 != self.stop_throttle:
            self.motor_go = now

    def moving(self):
        """False: the motors have been on stop for roll_time; True: driving; None: no motor topic."""
        now = U.now_sec(self)
        if self.motor_seen is None or now - self.motor_seen > 1.0:
            return None
        return self.motor_go is not None and now - self.motor_go < self.roll_time

    def on_odom(self, msg):
        raw, _ = U.pose_from_odom(msg)
        self.raw_zed = raw
        if self.guard is not None:
            t = msg.header.stamp.sec + 1e-9 * msg.header.stamp.nanosec
            raw = self.guard.update(t, raw, msg.pose.pose.position.z, moving=self.moving())
            ok = not self.guard.bad
            if ok != self.was_ok:
                if not ok:
                    self.get_logger().warn('ZED tracking jumped (%s): dead-reckoning on the gyro, mapping paused'
                                           % self.guard.check.last_reason)
                else:
                    self.get_logger().info('tracking good again (%d jumps so far)' % self.guard.n_jumps)
                self.was_ok = ok
            self.ok_pub.publish(Bool(data=ok))
        self.raw = raw
        self.raw_hist.append((msg.header.stamp.sec + 1e-9 * msg.header.stamp.nanosec, raw))
        if self.enabled:
            self.loc.predict(raw, msg.header.stamp.sec + 1e-9 * msg.header.stamp.nanosec)
            pose = self.loc.corrected(raw)
            C = self.loc.C
        else:
            pose, C = raw, Pose2D(0.0, 0.0, 0.0)
        out = Odometry()
        out.header.stamp = msg.header.stamp
        out.header.frame_id = self.map_frame
        out.child_frame_id = msg.child_frame_id
        out.pose.pose.position.x, out.pose.pose.position.y = float(pose.x), float(pose.y)
        out.pose.pose.position.z = msg.pose.pose.position.z
        qx, qy, qz, qw = quat_from_yaw(pose.yaw)
        out.pose.pose.orientation.x, out.pose.pose.orientation.y = qx, qy
        out.pose.pose.orientation.z, out.pose.pose.orientation.w = qz, qw
        out.twist = msg.twist
        self.odom_pub.publish(out)
        # TF: pose of sar_map in odom = T^-1, T = the whole correction (guard and map): pose = T o zed
        Ci = inverse(compose(pose, inverse(self.raw_zed)))
        tf = TransformStamped()
        tf.header.stamp = msg.header.stamp
        tf.header.frame_id = self.odom_frame
        tf.child_frame_id = self.map_frame
        tf.transform.translation.x, tf.transform.translation.y = float(Ci.x), float(Ci.y)
        qx, qy, qz, qw = quat_from_yaw(Ci.yaw)
        tf.transform.rotation.x, tf.transform.rotation.y = qx, qy
        tf.transform.rotation.z, tf.transform.rotation.w = qz, qw
        self.tf_pub.sendTransform(tf)

    def on_mat_points(self, msg):
        """Floor points of the zone colours (car frame, at their stamp) -> particle weights + correction."""
        d = U.json_from(msg)
        if not d or not d.get('points') or self.raw is None or not self.raw_hist or not self.map_correction:
            return
        if self.raw_zed is None or math.hypot(self.raw_zed.x, self.raw_zed.y) < 0.05:
            return                                # still on the start mark: the mark is trusted
        if self.guard is not None and self.guard.bad:
            return                                # the ZED pose is jumping: don't place landmarks with it
        # the points were seen at d['stamp']; the car has moved since: bring them into the car frame now
        t = float(d.get('stamp', 0.0))
        then = min(self.raw_hist, key=lambda e: abs(e[0] - t))
        if abs(then[0] - t) > 0.5:
            return
        rel = relative(self.raw, then[1])         # the car then, seen from the car now
        c, s = math.cos(rel.yaw), math.sin(rel.yaw)
        obs = {}
        for colour, pts in d['points'].items():
            q = np.asarray(pts, dtype=float).reshape(-1, 2)
            if len(q):
                obs[colour] = np.stack([rel.x + c * q[:, 0] - s * q[:, 1], rel.y + s * q[:, 0] + c * q[:, 1]], 1)
        used = self.loc.correct_zones(self.raw, obs, self.zones, **self.zone_kw)
        now = U.now_sec(self)
        for colour, (n, on) in used.items():
            if now - self.zone_logged.get(colour, -1e9) > 5.0:
                self.zone_logged[colour] = now
                est = self.loc.estimate()
                self.get_logger().info('zone landmark: %s tape in view (%d points, %.0f%% on the outline), '
                                       'pose now (%.2f, %.2f) %+.0f deg'
                                       % (colour, n, 100 * on, est.x, est.y, math.degrees(est.yaw)))

    def on_scan(self, msg):
        self.check_start(msg)
        if not self.enabled or self.raw is None:
            return
        if self.offset is None or self.offset[2] < 5:
            frame = self.scan_frame or msg.header.frame_id
            sp = U.sensor_pose(self.tf_buffer, self.odom_frame, frame, self.raw_zed, self.sensor_offset)
            rel = relative(self.raw_zed, sp)
            n = 0 if self.offset is None else self.offset[2]
            self.offset = (rel.x, rel.y, n + 1)
        if self.start_fit and self.raw_zed is not None and math.hypot(self.raw_zed.x, self.raw_zed.y) < 0.05:
            self.fit_start(msg)
            return
        if not self.map_correction or not self.correct_while_moving() or not self.loc.needs_update(self.raw):
            return
        self.loc.correct(self.raw, Scan.from_msg(msg), (self.offset[0], self.offset[1]))

    def fit_start(self, msg):
        """Car still at the start: re-fit its pose on the last few scans every few scans; the newest fit
        before it moves is the one the run starts from."""
        self.fit_buf = (self.fit_buf + [Scan.from_msg(msg)])[-self.fit_scans:]
        self.fit_n += 1
        if self.fit_n % self.fit_scans:
            return
        if self.auto_corner:
            self.fit_corner()
            return
        p, best, nom = fit_start_pose(self.prior, self.fit_buf, self.arena.start, (self.offset[0], self.offset[1]),
                                      xy_range=self.fit_range)
        if not self.fit_apply:
            self.check_mark(p, best, nom)
            return
        if p is None or best < self.fit_min or best - nom < self.fit_gain:
            if self.fit_pose is None:
                self.fit_frac = nom
            if self.fit_pose is None and self.fit_n == self.fit_scans:
                self.get_logger().info('START FIT: keeping the mark (%.0f%% of beams on the map there, best nearby %.0f%%)'
                                       % (100 * nom, 100 * best))
            return
        moved = self.fit_pose is None or math.hypot(p.x - self.fit_pose.x, p.y - self.fit_pose.y) > 0.05 or \
            abs(p.yaw - self.fit_pose.yaw) > math.radians(2.5)
        self.loc.set_pose(self.raw, p)
        self.fit_pose = p
        self.fit_frac = best
        if moved:
            s = self.arena.start
            self.get_logger().info('START FIT: the scans put the car at (%.2f, %.2f) %+.0f deg, %.2f m from the mark '
                                   '(%.2f, %.2f): %.0f%% of beams on the map there, %.0f%% at the mark'
                                   % (p.x, p.y, math.degrees(p.yaw), math.hypot(p.x - s.x, p.y - s.y), s.x, s.y,
                                      100 * best, 100 * nom))

    def check_mark(self, p, best, nom):
        """Trust the mark: start exactly on it; say how well the scans agree, and warn if they put the
        car somewhere else (placed wrongly, or the wrong start colour)."""
        s = self.arena.start
        if self.fit_pose is None:
            self.loc.set_pose(self.raw, s)
            self.fit_pose = s
            self.fit_frac = nom
        off = math.hypot(p.x - s.x, p.y - s.y) if p is not None else 0.0
        key = (round(off, 1), round(nom, 1))
        if key == getattr(self, '_mark_logged', None):
            return
        self._mark_logged = key
        far = p is not None and best - nom >= self.fit_gain and (off > 0.15 or abs(p.yaw - s.yaw) > math.radians(4))
        if far:
            self.get_logger().warn('START CHECK: the run starts ON the %s mark (%.2f, %.2f), but the scans fit best '
                                   '%.2f m away at (%.2f, %.2f) %+.0f deg (%.0f%% of beams there, %.0f%% on the mark). '
                                   'Is the car squared on the mark, and is start_corner the right colour?'
                                   % (self.corner, s.x, s.y, off, p.x, p.y, math.degrees(p.yaw), 100 * best, 100 * nom))
        else:
            self.get_logger().info('START CHECK OK: on the %s mark (%.2f, %.2f), %.0f%% of beams on the map'
                                   % (self.corner, s.x, s.y, 100 * nom))

    def correct_while_moving(self):
        """Scan matching once the car drives: only if the start fit explained under moving_fit_threshold
        of the beams (or there was no start fit)."""
        on = self.moving_fit_threshold <= 0 or self.fit_frac is None or self.fit_frac < self.moving_fit_threshold
        if not self.moving_mode_logged:
            self.moving_mode_logged = True
            if on:
                self.get_logger().info('MAP CORRECTION while driving: ON (start fit %s, threshold %.0f%%)'
                                       % ('none' if self.fit_frac is None else '%.0f%%' % (100 * self.fit_frac),
                                          100 * self.moving_fit_threshold))
            else:
                self.get_logger().info('MAP CORRECTION while driving: OFF, ZED odometry from the fitted start '
                                       '(start fit %.0f%% >= %.0f%%)' % (100 * self.fit_frac,
                                                                         100 * self.moving_fit_threshold))
        return on

    def fit_corner(self):
        """start_corner:=auto: fit the still scans at every corner's start mark; the car is in the corner
        that fits best. Re-fitted every few scans until the car moves; the newest result is used."""
        off = (self.offset[0], self.offset[1])
        corner, p, best, sure, scores = find_start_corner(self.prior, self.fit_buf, self.marks, off,
                                                          xy_range=self.fit_range, min_fit=self.fit_min)
        if corner is None or p is None:
            return
        text = ', '.join('%s %.0f%%' % (c, 100 * scores[c]) for c in U.CORNERS if c in scores)
        if not sure and self.found_corner is not None:
            return                    # keep the last confident answer
        if (corner, sure) != self.published or self.fit_pose is None or \
                math.hypot(p.x - self.fit_pose.x, p.y - self.fit_pose.y) > 0.05:
            m = self.marks[corner]
            log = self.get_logger().info if sure else self.get_logger().warn
            log('START CORNER %s%s: car at (%.2f, %.2f) %+.0f deg, %.2f m from the mark. Beams on the map from '
                'each corner: %s' % (corner, '' if sure else ' (UNSURE: the mission will not start; square the car '
                                     'in its zone and relaunch, or give start_corner:=%s)' % corner,
                                     p.x, p.y, math.degrees(p.yaw), math.hypot(p.x - m.x, p.y - m.y), text))
        # trust the mark (start_fit_apply false): exactly on the found corner's mark
        self.loc.set_pose(self.raw, p if self.fit_apply else self.marks[corner])
        self.fit_pose = p
        self.fit_frac = best
        if (corner, sure) != self.published:
            self.publish_corner(corner, sure, text)
        if sure:
            self.found_corner = corner

    def publish_corner(self, corner, sure, why):
        self.published = (corner, sure)
        m = String()
        m.data = json.dumps({'corner': corner, 'sure': bool(sure), 'why': why})
        self.corner_pub.publish(m)

    def check_start(self, msg):
        """Before the car moves: is the long wall on the side start_corner says? (1 Dec: the car was
        placed with the wall on its left for SW, which mirrors everything.)"""
        if self.expect_side is None or len(self.start_checks) >= 20:
            return
        if self.raw_zed is not None and math.hypot(self.raw_zed.x, self.raw_zed.y) > 0.1:
            self.start_checks = [None] * 20          # already moving: too late to check
            return
        side, ml, mr = wall_side(msg.ranges, msg.angle_min, msg.angle_increment)
        self.start_checks.append(side)
        if self.prior is not None and len(self.start_checks) % 4 == 0:
            sc = start_corner_scores(self.prior, (self.arena.size_x, self.arena.size_y), Scan.from_msg(msg),
                                     inset=float(U.param(self, 'start_inset', 0.75)),
                                     heading=U.param(self, 'start_heading', 'edge'),
                                     sensor_offset=(self.offset[0], self.offset[1]) if self.offset else
                                     (self.sensor_offset, 0.0))
            if sc:
                self.corner_scores.append(sc)
        if len(self.start_checks) < 20:
            return
        self.check_corner_by_map()
        seen = max(set(self.start_checks), key=self.start_checks.count)
        if seen is None:
            self.get_logger().warn('START CHECK: no wall seen beside the car (left %.1f m, right %.1f m). '
                                   'Is it squared to the long wall in the %s zone?' % (ml, mr, self.corner))
        elif seen == self.expect_side:
            self.get_logger().info('START CHECK OK: long wall on the %s, as %s expects' % (seen, self.corner))
        else:
            other = {'SW': 'NW', 'NW': 'SW', 'SE': 'NE', 'NE': 'SE'}[self.corner]
            self.get_logger().error('START CHECK FAILED: the long wall is on the car\'s %s, but start_corner %s '
                                    'expects it on the %s. Either the car is in the %s corner (relaunch with '
                                    'start_corner:=%s) or it is facing the wrong way.'
                                    % (seen, self.corner, self.expect_side, other, other))

    def check_corner_by_map(self):
        """Which corner's start mark does the scan fit best on the map? Catches a car in the wrong
        zone (with the obstacle map: any corner; walls only: just the mirrored one)."""
        if not self.corner_scores:
            return
        avg = dict((c, sum(s.get(c, 0.0) for s in self.corner_scores) / len(self.corner_scores))
                   for c in ('SW', 'SE', 'NE', 'NW'))
        best = max(avg, key=avg.get)
        name = lambda c: '%s (%s)' % (c, self.corner_colour[c]) if c in self.corner_colour else c
        text = ', '.join('%s %.0f%%' % (name(c), 100 * avg[c]) for c in ('SW', 'SE', 'NE', 'NW'))
        mine = avg.get(self.corner, 0.0)
        close = [c for c in avg if c != self.corner and avg[c] > mine - 0.15]
        if best != self.corner and avg[best] - mine > 0.15:
            self.get_logger().error('START CHECK (map) FAILED: the view fits %s best, not start_corner %s. '
                                    'Scan explained from each start mark: %s. Relaunch with start_corner:=%s '
                                    'or move the car.' % (name(best), name(self.corner), text, best))
        elif close:
            self.get_logger().warn('START CHECK (map) UNSURE: from here %s looks the same as %s (nothing on the '
                                   'map in view). Scan explained from each start mark: %s'
                                   % (name(self.corner), ' / '.join(name(c) for c in close), text))
        else:
            self.get_logger().info('START CHECK (map) OK: %s. Scan explained from each start mark: %s'
                                   % (name(self.corner), text))

    def publish_status(self):
        st = dict(self.loc.status) if self.enabled else {'state': 'no prior map'}
        if self.guard is not None:
            st['tracking_ok'] = not self.guard.bad
            st['tracking_jumps'] = self.guard.n_jumps
        self.status_pub.publish(U.json_msg(st))
        if self.enabled and st.get('state') == 'holding':
            self.get_logger().warn('localizer holding (scan does not match the map well): %s' % st,
                                   throttle_duration_sec=10.0)


def main(args=None):
    U.spin(Localizer, args)


if __name__ == '__main__':
    main()
