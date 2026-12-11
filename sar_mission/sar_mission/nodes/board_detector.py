"""board_detector: YOLO (ONNX, run with OpenCV DNN) -> /sar/detections.

"Detect far, classify close":
  * detector model (model_path): classes such as board, exit_sign, cone, box. Finds boards from far.
  * optional classifier (classifier_path): run on each board crop that is at least
    classify_min_px tall; outputs SAFE / INJURED / HOSTAGE / THREAT / BACK / NOT_TARGET probabilities.
  * alternatively a single detector whose classes ARE the target classes (detector_gives_class:=true).
Card recognizer (core/card_recognizer.py): reference photos of the actual cards (folder card_refs,
files named CLASS[_STARCOLOUR]_*.png; the package ships the 12 photographed so far in cards/).
It straightens each card and compares it with small templates of the references, so it works down
to ~50-60 px card height (4-5 m at 720p); the ORB feature matcher double-checks big cards.
  * with a detector: every card box at least match_min_px tall is classified by the recognizer;
    a good match sets the class (and, for SAFE cards, the star colour read from the image);
  * without a detector model: the recognizer searches whole frames at matcher_rate Hz (white card
    outlines + one feature search). Reliable from ~140 px (2 m), patchy further away, so:
  * "look" crops (look_at_targets): cards the tracker already knows about (e.g. from map_diff or an
    earlier sighting) are projected into the image and classified in that region, even far away.
  * depth proposals (depth_proposals): things standing up from the floor in the depth image
    (using the floor plane from depth_scan on /sar/floor) are searched for a card the same way.
    Together these classify ~80-90% of cards at 60-140 px in our synthetic test, vs ~45% for the
    whole-frame search alone (tools/card_bench, KNOWN_MAP.md).

Output format: see core/perception.py (String JSON, works on Foxy and Humble).
"""
import os

import numpy as np

from ..core.card_matcher import CardMatcher
from ..core.card_recognizer import CardRecognizer
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String

from ..core.perception import card_regions, encode_detections, horizon_fn, standing_card, standing_objects
from . import ros_utils as U

TARGETS = ('SAFE', 'INJURED', 'HOSTAGE', 'THREAT')


def letterbox(img, size):
    import cv2
    h, w = img.shape[:2]
    r = min(size / float(h), size / float(w))
    nh, nw = int(round(h * r)), int(round(w * r))
    out = np.full((size, size, 3), 114, dtype=np.uint8)
    top, left = (size - nh) // 2, (size - nw) // 2
    out[top:top + nh, left:left + nw] = cv2.resize(img, (nw, nh))
    return out, r, left, top


def parse_yolov8(output, conf_thr, r, left, top, n_classes):
    """YOLOv8 ONNX output (1, 4 + nc, N) -> list of (x1, y1, x2, y2, conf, cls) in original pixels."""
    out = np.squeeze(output)
    if out.shape[0] != 4 + n_classes:
        out = out.T
    boxes, scores = out[:4].T, out[4:4 + n_classes].T
    cls = scores.argmax(axis=1)
    conf = scores.max(axis=1)
    keep = conf >= conf_thr
    res = []
    for (cx, cy, w, h), c, k in zip(boxes[keep], conf[keep], cls[keep]):
        x1 = (cx - w / 2 - left) / r
        y1 = (cy - h / 2 - top) / r
        res.append([float(x1), float(y1), float(x1 + w / r), float(y1 + h / r), float(c), int(k)])
    return res


class BoardDetector(Node):
    def __init__(self):
        super().__init__('board_detector')
        self.names = list(U.param(self, 'class_names', ['card', 'star', 'cone', 'box']))
        self.cls_names = [n.upper() for n in U.param(self, 'classifier_names',
                                                      ['SAFE', 'INJURED', 'HOSTAGE', 'THREAT', 'BACK', 'NOT_TARGET'])]
        self.detector_gives_class = bool(U.param(self, 'detector_gives_class', False))
        self.imgsz = int(U.param(self, 'imgsz', 1280))
        self.conf = float(U.param(self, 'conf_threshold', 0.35))
        self.nms = float(U.param(self, 'nms_threshold', 0.5))
        self.cls_size = int(U.param(self, 'classifier_size', 224))
        self.cls_min_px = int(U.param(self, 'classify_min_px', 70))
        self.min_period = 1.0 / float(U.param(self, 'max_rate', 8.0))
        self.net = self._load(os.path.expanduser(U.param(self, 'model_path', '~/sar_models/detector.onnx')))
        self.cls_net = self._load(os.path.expanduser(U.param(self, 'classifier_path', '~/sar_models/classifier.onnx')),
                                  required=False)
        self.last = 0.0
        self._searched = 0
        self.region_pool = None
        self.rec_pool = None
        self.matcher = None
        self.match_min_px = int(U.param(self, 'match_min_px', 40))
        self.full_frame = bool(U.param(self, 'matcher_full_frame', True))
        self.matcher_period = 1.0 / float(U.param(self, 'matcher_rate', 2.0))
        # ---- time budget per frame (7 Dec: one frame every ~3 s while driving, set to 2 Hz) ----
        # frames with no card outline were the slow ones: the ink-region fallback and the feature
        # search ran on every one of them, plus up to 2 look and 2 depth region searches (each a
        # template search, ~1-2 s on the Jetson). Now the fallbacks take turns and the region searches
        # share one budget; the newest frame is always the one processed.
        self.colour_every = max(1, int(U.param(self, 'colour_every', 2)))
        self.feature_every = max(1, int(U.param(self, 'feature_every', 2)))
        self.region_budget = max(0, int(U.param(self, 'region_budget', 2)))
        self.use_horizon = bool(U.param(self, 'use_horizon', True))
        self.horizon_margin = float(U.param(self, 'horizon_margin', 0.12))
        self.back_depth_check = bool(U.param(self, 'back_depth_check', True))
        self.n_frames = 0
        self.latest = None
        self.stats = {'frames': 0, 'busy': 0.0, 'faces': 0, 'backs': 0, 'backs_dropped': 0, 'age': 0.0}
        if bool(U.param(self, 'use_matcher', True)):
            ref_dir = os.path.expanduser(str(U.param(self, 'card_refs', '') or self._default_refs()))
            try:
                if bool(U.param(self, 'use_recognizer', True)):
                    # refine_from 0.45 (was 0.3): pale floor patches score 0.3-0.6 and each one was refined
                    # (~100 template matches); ZED card videos: 212 vs 214 of 564 frames read, the empty
                    # court in half the time
                    # min_card_px 25 (was 40): at 640x360 a card is ~37 px at 3 m, so outlines under 40 px
                    # (beyond ~2.8 m) were never looked for and only the ink-region fallback reached them
                    rk = dict(min_score=float(U.param(self, 'min_score', 0.60)),
                              refine_from=float(U.param(self, 'refine_from', 0.45)),
                              min_px=int(U.param(self, 'min_card_px', 25)))
                    # region search (look / depth / ink regions): 9 Dec, the car's 8 Dec frames: a template
                    # search at 0.75 size keeping the best 2 hits read 147 vs 124 of 225 frames with a known
                    # card, in 108 vs 202 ms per region (0 vs 1 wrong); ZED videos 280 vs 283 of 564
                    tune = dict(locate_shrink=float(U.param(self, 'locate_shrink', 0.75)),
                                locate_top=int(U.param(self, 'locate_top', 2)))
                    self.matcher = CardRecognizer(ref_dir, **rk)
                    for k, v in tune.items():
                        setattr(self.matcher, k, v)
                    # region searches on worker threads while the whole-frame search runs (OpenCV's template
                    # matching releases the GIL); each worker has its own recognizer (nothing shared)
                    nthreads = int(U.param(self, 'region_threads', 0))
                    if nthreads > 0:
                        import queue
                        from concurrent.futures import ThreadPoolExecutor
                        self.rec_pool = queue.Queue()
                        for _ in range(nthreads):
                            r2 = CardRecognizer(ref_dir, **rk)
                            for k, v in tune.items():
                                setattr(r2, k, v)
                            self.rec_pool.put(r2)
                        self.region_pool = ThreadPoolExecutor(max_workers=nthreads)
                else:      # the older ORB-only matcher
                    self.matcher = CardMatcher(ref_dir, min_inliers=int(U.param(self, 'match_min_inliers', 15)))
                self.get_logger().info('card %s: %d reference cards from %s' % (
                    type(self.matcher).__name__, len(self.matcher), ref_dir))
                if len(self.matcher) == 0:
                    self.matcher = None
            except Exception as e:   # noqa: BLE001 - cv2 missing ORB etc.
                self.get_logger().error('card matcher not available: %s' % e)
                self.matcher = None
                self.matcher_error = str(e)
        # ---- look at cards the tracker knows about (projected into the image) ----
        self.look = bool(U.param(self, 'look_at_targets', True)) and isinstance(self.matcher, CardRecognizer)
        self.look_period = 1.0 / float(U.param(self, 'look_rate', 2.0))
        self.look_max = int(U.param(self, 'look_max', 2))
        self.card_h = float(U.param(self, 'card_height', 0.42))
        self.cam_h = float(U.param(self, 'camera_height', 0.25))
        self.odom_frame = U.param(self, 'odom_frame', 'odom')
        self.last_look = 0.0
        self.look_cands = []
        self.K = None
        # ---- depth proposals ----
        self.use_depth = bool(U.param(self, 'depth_proposals', True)) and isinstance(self.matcher, CardRecognizer)
        self.depth = None
        self.depth_K = None
        self.floor = None
        if self.use_depth:
            self.create_subscription(Image, U.param(self, 'depth_topic', '/zed/zed_node/depth/depth_registered'),
                                     self.on_depth, U.SENSOR_QOS)
            self.create_subscription(CameraInfo, U.param(self, 'depth_info_topic', '/zed/zed_node/depth/camera_info'),
                                     self.on_depth_info, U.SENSOR_QOS)
            self.create_subscription(String, '/sar/floor', self.on_floor, U.RELIABLE_QOS)
        if self.look or self.use_depth:
            self.create_subscription(CameraInfo, U.param(self, 'rgb_info_topic', '/zed/zed_node/rgb/camera_info'),
                                     self.on_info, U.SENSOR_QOS)
        if self.look:
            import tf2_ros
            self.tf_buffer = tf2_ros.Buffer()
            self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)
            self.create_subscription(String, '/sar/targets', self.on_targets, U.RELIABLE_QOS)
        self.pub = self.create_publisher(String, '/sar/detections', U.RELIABLE_QOS)
        self.create_subscription(Image, U.param(self, 'rgb_topic', '/zed/zed_node/rgb/image_rect_color'),
                                 self.on_image, U.SENSOR_QOS)
        if self.net is None:
            if self.matcher is not None and self.full_frame:
                # on_image only keeps the newest frame; this timer processes it (a slow frame no longer
                # leaves older frames queued behind it)
                self.create_timer(self.matcher_period, self._tick)
            else:
                # 9 Dec: this said only "no detector model loaded" while the real fault was the recognizer
                why = getattr(self, 'matcher_error', None) or 'no reference cards / use_matcher false'
                self.create_timer(30.0, lambda: self.get_logger().error(
                    'CARD READING IS OFF: the card recognizer did not load (%s) and there is no detector '
                    'model. No card can be read this run.' % why))
        self.create_timer(30.0, self._report)

    @staticmethod
    def _default_refs():
        try:
            from ament_index_python.packages import get_package_share_directory
            return os.path.join(get_package_share_directory('sar_mission'), 'cards')
        except Exception:   # noqa: BLE001
            return '~/sar_models/cards'

    def on_targets(self, msg):
        d = U.json_from(msg)
        if d:
            self.look_cands = list(d.get('candidates') or [])

    def on_info(self, msg):
        self.K = U.intrinsics(msg)

    def on_depth(self, msg):
        self.depth = U.image_to_numpy(msg)

    def on_depth_info(self, msg):
        self.depth_K = U.intrinsics(msg)

    def on_floor(self, msg):
        d = U.json_from(msg)
        if d and 'n' in d:
            self.floor = (d['n'], d['d'])

    def _depth_regions(self, img_shape):
        """Regions where something stands up from the floor, in image pixels, nearest first."""
        if not self.use_depth or self.depth is None or self.depth_K is None or self.floor is None:
            return []
        fx, fy, cx, cy = self.depth_K
        objs = standing_objects(self.depth, fx, fy, cx, cy, self.floor, step=4)
        sx, sy = img_shape[1] / float(self.depth.shape[1]), img_shape[0] / float(self.depth.shape[0])
        return card_regions(objs, fx, fy, card_h=self.card_h, scale=(sx, sy))

    def _items_from(self, results, source):
        items = []
        for m in results:
            bb = m.bbox()
            if bb is None:
                continue
            bb = [float(v) for v in bb]
            if getattr(m, 'back', False):
                items.append({'kind': 'board', 'bbox': bb, 'conf': 0.5, 'back': True, 'source': source})
                continue
            it = {'kind': 'board', 'bbox': bb, 'conf': float(m.conf), 'source': source,
                  'probs': dict((k, float(v)) for k, v in m.probs().items()),
                  'inliers': int(getattr(m, 'inliers', 0))}
            if m.cls == 'SAFE':
                it['star'] = m.star
            items.append(it)
        return items

    def _tick(self):
        msg, self.latest = self.latest, None
        if msg is None:
            return
        t0 = U.now_sec(self)
        stamp = msg.header.stamp.sec + 1e-9 * msg.header.stamp.nanosec
        if stamp > 0:
            self.stats['age'] += max(0.0, t0 - stamp)
        self._matcher_only(msg, t0)
        self.stats['frames'] += 1
        self.stats['busy'] += U.now_sec(self) - t0

    def _report(self):
        s = self.stats
        if self.net is None and not (self.matcher and self.full_frame):
            return
        if s['frames'] == 0:
            self.get_logger().warn('board_detector: no frames processed in 30 s (is the camera publishing?)')
            return
        self.get_logger().info(
            'board_detector: %.2f frames/s, %.2f s per frame, frame age %.2f s; faces %d, backs %d (+%d dropped '
            'by the depth check)%s' % (s['frames'] / 30.0, s['busy'] / s['frames'], s['age'] / s['frames'],
                                       s['faces'], s['backs'], s['backs_dropped'],
                                       '' if self.net is not None else ' [no detector model: recognizer only]'))
        for k in s:
            s[k] = 0 if isinstance(s[k], int) else 0.0

    def _horizon(self, img_shape):
        """u -> horizon row in the colour image, from depth_scan's floor plane (None if unknown)."""
        if not self.use_horizon or self.floor is None:
            return None
        K = self.K
        if K is None and self.depth_K is not None and self.depth is not None:
            sx = img_shape[1] / float(self.depth.shape[1])
            sy = img_shape[0] / float(self.depth.shape[0])
            fx, fy, cx, cy = self.depth_K
            K = (fx * sx, fy * sy, cx * sx, cy * sy)
        return horizon_fn(self.floor, K) if K is not None else None

    def _check_backs(self, items, img_shape):
        """Drop backs the depth image says are not an upright card (floor patches, box sides)."""
        if not self.back_depth_check or self.depth is None or self.depth_K is None:
            return items
        fx, fy = self.depth_K[0], self.depth_K[1]
        scale = (self.depth.shape[1] / float(img_shape[1]), self.depth.shape[0] / float(img_shape[0]))
        out = []
        for it in items:
            if it.get('back') and standing_card(self.depth, it['bbox'], fx, fy, scale=scale,
                                                card_h=self.card_h) is False:
                self.stats['backs_dropped'] += 1
                continue
            out.append(it)
        return out

    def _matcher_only(self, msg, now):
        """No detector model: find and classify cards with the recognizer (or ORB matcher) alone."""
        img = np.ascontiguousarray(U.image_to_numpy(msg))
        k = self.n_frames
        self.n_frames += 1
        colour = k % self.colour_every == 0
        recog = isinstance(self.matcher, CardRecognizer)
        parallel = recog and self.region_pool is not None
        # region searches: one shared budget (the ink-region fallback takes one on its frames); look
        # (tracked cards) and depth proposals take turns going first. On threads they start before the
        # whole-frame search (so they cannot skip what it finds: duplicates are dropped afterwards).
        budget = max(0, self.region_budget - (1 if colour else 0)) if recog else 0
        futures = []
        if parallel:
            jobs = self._region_jobs(img, msg.header.frame_id, now, [], budget, k)
            futures = [self.region_pool.submit(self._classify_job, img, job) for job in jobs]
        if recog:
            found = self.matcher.find_all(img, max_cards=4, include_backs=True, colour_regions=colour,
                                          features=k % self.feature_every == 0,
                                          horizon=self._horizon(img.shape), top_margin=self.horizon_margin)
        else:
            found = [m for m in self.matcher.find_all(img, max_cards=3)
                     if m.bbox() is not None and m.bbox()[3] - m.bbox()[1] >= self.match_min_px * 0.8]
        items = self._items_from(found, 'matcher')
        if parallel:
            for job, fut in zip(jobs, futures):
                try:
                    got = fut.result()
                except Exception as e:   # noqa: BLE001 - a worker failing must not stop the detector
                    self.get_logger().warn('region search failed: %s' % e, throttle_duration_sec=30.0)
                    continue
                items += [it for it in got if not self._covered(it, items)]
        elif recog:
            for job in self._region_jobs(img, msg.header.frame_id, now, items, budget, k):
                items += [it for it in self._classify_job(img, job, self.matcher) if not self._covered(it, items)]
        items = self._check_backs(items, img.shape)
        self.stats['faces'] += sum(1 for it in items if it.get('probs'))
        self.stats['backs'] += sum(1 for it in items if it.get('back'))
        self.pub.publish(String(data=encode_detections(now, msg.header.frame_id, items,
                                                       img.shape[1], img.shape[0],
                                                       image_stamp=U.stamp_sec(msg))))

    @staticmethod
    def _covered(it, items):
        """A region result that repeats a card already in items (overlapping box)."""
        b = it.get('bbox')
        if not b:
            return False
        for o in items:
            ob = o.get('bbox')
            if ob and _box_iou(b, ob) >= 0.3:
                return True
        return False

    def _classify_job(self, img, job, rec=None):
        """One region search: job = (box, expected card height px, source, track id)."""
        box, hp, source, tid = job
        own = rec is None
        if own:
            rec = self.rec_pool.get()
        try:
            got = self._items_from(rec.classify_region(img, box, card_h=hp), source)
        finally:
            if own:
                self.rec_pool.put(rec)
        if tid is not None:
            for it in got:
                it['track_id'] = tid
        return got

    def _region_jobs(self, img, cam_frame, now, items, budget, k):
        """The regions to search this frame, within the budget: look (tracked cards projected into the
        image) and depth proposals, taking turns going first."""
        jobs = []
        order = (self._look_jobs, self._proposal_jobs) if k % 2 == 0 else (self._proposal_jobs, self._look_jobs)
        for fn in order:
            if budget - len(jobs) <= 0:
                break
            jobs += fn(img, cam_frame, now, items, budget - len(jobs))
        self._searched = len(jobs)
        return jobs

    def _proposal_jobs(self, img, cam_frame, now, items, max_regions):
        """Depth-proposal regions that no detection covers yet (at most look_max per frame)."""
        regions = self._depth_regions(img.shape)
        if not regions:
            return []
        boxes = [it['bbox'] for it in items if it.get('bbox')]
        min_px = getattr(self.matcher, 'min_px', 40)
        free = [(b, hp) for b, hp in regions if hp >= min_px and
                not any(o[0] <= (b[0] + b[2]) / 2 <= o[2] and o[1] <= (b[1] + b[3]) / 2 <= o[3] for o in boxes)]
        n = min(self.look_max, max_regions, len(free))
        return [(b, hp, 'depth', None) for b, hp in free[:n]]

    def _look_jobs(self, img, cam_frame, now, items, max_regions):
        """Cards the tracker knows about but hasn't confirmed, projected into the image (works further
        away than the whole-frame search)."""
        if not self.look or self.K is None or not self.look_cands or now - self.last_look < self.look_period:
            return []
        tf = U.lookup(self.tf_buffer, cam_frame, self.odom_frame)       # odom -> optical
        cam = U.lookup(self.tf_buffer, self.odom_frame, cam_frame)      # camera position in odom
        if tf is None or cam is None:
            return []
        self.last_look = now
        R, t = tf
        fx, fy, cx, cy = self.K
        h, w = img.shape[:2]
        floor_z = cam[1][2] - self.cam_h
        views = []
        for c in self.look_cands:
            p = R @ np.array([c['x'], c['y'], floor_z + self.card_h / 2.0]) + t
            if not (0.5 < p[2] < 5.5):
                continue
            u, v = cx + fx * p[0] / p[2], cy + fy * p[1] / p[2]
            hp = fy * self.card_h / p[2]
            if hp < getattr(self.matcher, 'min_px', 40) or not (-0.2 * hp < u < w + 0.2 * hp) or not (0 < v < h):
                continue
            if any(it['bbox'][0] <= u <= it['bbox'][2] and it['bbox'][1] <= v <= it['bbox'][3] for it in items):
                continue                                  # already seen in this frame
            views.append((p[2], u, v, hp, c.get('id')))
        n = min(self.look_max, max_regions)
        out = []
        for _, u, v, hp, tid in sorted(views)[:n]:
            box = [max(0.0, u - 0.8 * hp), max(0.0, v - 0.8 * hp), min(w - 1.0, u + 0.8 * hp), min(h - 1.0, v + 0.8 * hp)]
            out.append((box, hp, 'look', tid))
        return out

    def _load(self, path, required=True):
        if not os.path.exists(path):
            if required:
                self.get_logger().warn('model not found: %s' % path)
            return None
        import cv2
        net = cv2.dnn.readNetFromONNX(path)
        if bool(U.param(self, 'use_cuda', True)):
            try:
                net.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA)
                net.setPreferableTarget(cv2.dnn.DNN_TARGET_CUDA_FP16)
            except Exception:   # noqa: BLE001 - OpenCV built without CUDA
                pass
        self.get_logger().info('loaded %s' % path)
        return net

    def on_image(self, msg):
        now = U.now_sec(self)
        if self.net is None:
            if self.matcher is not None and self.full_frame:
                self.latest = msg               # processed by _tick at matcher_rate
            return
        if now - self.last < self.min_period:
            return
        self.last = now
        import cv2
        img = np.ascontiguousarray(U.image_to_numpy(msg))
        lb, r, left, top = letterbox(img, self.imgsz)
        blob = cv2.dnn.blobFromImage(lb, 1 / 255.0, (self.imgsz, self.imgsz), swapRB=True, crop=False)
        self.net.setInput(blob)
        dets = parse_yolov8(self.net.forward(), self.conf, r, left, top, len(self.names))
        if dets:
            keep = cv2.dnn.NMSBoxes([[d[0], d[1], d[2] - d[0], d[3] - d[1]] for d in dets],
                                    [d[4] for d in dets], self.conf, self.nms)
            keep = np.array(keep).reshape(-1).tolist()
            dets = [dets[i] for i in keep]
        items = []
        for x1, y1, x2, y2, c, k in dets:
            name = self.names[k] if k < len(self.names) else str(k)
            # 'card' = a target card, 'star' = the coloured star on SAFE cards (its colour says which
            # exits may be used); the older names 'board' / 'exit_sign' still work
            name = {'card': 'board', 'star': 'exit_sign'}.get(name, name)
            it = {'kind': name, 'bbox': [x1, y1, x2, y2], 'conf': c}
            if self.detector_gives_class and name.upper() in TARGETS + ('BACK',):
                it['kind'] = 'board'
                if name.upper() == 'BACK':
                    it['back'] = True
                else:
                    it['label'] = name.upper()
            elif name == 'board' and self.cls_net is not None and (y2 - y1) >= self.cls_min_px:
                probs = self._classify(img, x1, y1, x2, y2)
                if probs is not None:
                    it['back'] = max(probs, key=probs.get) == 'BACK'
                    it['probs'] = dict((k2, v) for k2, v in probs.items() if k2 != 'BACK')
            if it.get('kind') == 'board' and self.matcher is not None and (y2 - y1) >= self.match_min_px:
                self._match(img, it, x1, y1, x2, y2)
            items.append(it)
        for job in self._look_jobs(img, msg.header.frame_id, now, [i for i in items if i.get('kind') == 'board'],
                                   self.look_max):
            items += self._classify_job(img, job, self.matcher)
        boards = [i for i in items if i.get('kind') == 'board']
        for job in self._proposal_jobs(img, msg.header.frame_id, now, boards, self.look_max):
            items += self._classify_job(img, job, self.matcher)
        self.pub.publish(String(data=encode_detections(now, msg.header.frame_id, items,
                                                       img.shape[1], img.shape[0],
                                                       image_stamp=U.stamp_sec(msg))))

    def _match(self, img, it, x1, y1, x2, y2):
        """Reference matching on the card box. A confident match decides the class (the classifier,
        if any, only keeps a vote); SAFE matches add the star colour read from the image."""
        if isinstance(self.matcher, CardRecognizer):
            res = self.matcher.classify_region(img, [x1, y1, x2, y2])
            m = res[0] if res else None
            if m is not None and m.back:
                it['back'] = True
                return
        else:
            h, w = img.shape[:2]
            pad = 0.15 * (y2 - y1)
            crop = img[int(max(0, y1 - pad)):int(min(h, y2 + pad)), int(max(0, x1 - pad)):int(min(w, x2 + pad))]
            m = self.matcher.match(crop, want_corners=False)
        if m is None:
            return
        mp = m.probs()
        if it.get('probs'):
            # weighted geometric blend: the matcher is trusted more the more confident it is
            a = m.conf
            keys = set(mp) | set(it['probs'])
            blend = dict((k, (max(mp.get(k, 1e-3), 1e-3) ** a) * (max(it['probs'].get(k, 1e-3), 1e-3) ** (1 - a)))
                         for k in keys)
            tot = sum(blend.values())
            it['probs'] = dict((k, v / tot) for k, v in blend.items())
        else:
            it['probs'] = mp
        it['match'] = {'cls': m.cls, 'inliers': getattr(m, 'inliers', 0),
                       'ref': getattr(m, 'ref', getattr(m, 'source', ''))}
        if m.cls == 'SAFE':
            it['star'] = m.star
        it['back'] = False

    def _classify(self, img, x1, y1, x2, y2):
        import cv2
        h, w = img.shape[:2]
        pad = 0.1 * (y2 - y1)
        crop = img[int(max(0, y1 - pad)):int(min(h, y2 + pad)), int(max(0, x1 - pad)):int(min(w, x2 + pad))]
        if crop.size == 0:
            return None
        blob = cv2.dnn.blobFromImage(crop, 1 / 255.0, (self.cls_size, self.cls_size), swapRB=True)
        self.cls_net.setInput(blob)
        logits = np.squeeze(self.cls_net.forward()).astype(float)
        if logits.min() < 0 or abs(logits.sum() - 1.0) > 1e-3:        # raw logits -> softmax
            e = np.exp(logits - logits.max())
            logits = e / e.sum()
        return dict(zip(self.cls_names, logits.tolist()))


def _box_iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def main(args=None):
    U.spin(BoardDetector, args)


if __name__ == '__main__':
    main()

