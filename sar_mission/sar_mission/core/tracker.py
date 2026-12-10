"""Target tracking: turns repeated detections into one list of targets with class, position, facing.

Position: each sighting is weighted by 1/sigma^2 with sigma ~ a + b*d^2 (stereo depth error grows
with distance squared). This is the whitened least-squares idea from HW3, which reduces to a
weighted mean for a single point.
Class: per-frame class probabilities are fused by summing log-probabilities and normalising
(the exp-normalise trick from our HW4 MCL weights).
Two sightings are the same target only if they are within merge_radius AND (if both have a
facing direction) face within max_normal_diff of each other: the arena photo shows two boards
standing ~0.4 m apart at ~90 degrees.
"""
import math

import numpy as np

TARGET_CLASSES = ('SAFE', 'INJURED', 'HOSTAGE', 'THREAT')
ALL_CLASSES = TARGET_CLASSES + ('NOT_TARGET',)
EPS = 0.02


def probs_from_label(label, conf):
    """Spread a single (label, confidence) over all classes."""
    label = label.upper()
    if label not in ALL_CLASSES:
        return None
    conf = min(max(conf, 0.0), 0.99)
    rest = (1.0 - conf) / (len(ALL_CLASSES) - 1)
    return dict((c, conf if c == label else rest) for c in ALL_CLASSES)


class Track(object):
    """The board's plane direction is kept as an undirected AXIS (averaged with doubled angles, so a
    noisy front view and back view don't cancel). Which side carries the print is a separate vote:
    a classified front view from one side, or the blank back seen from the other."""

    def __init__(self, tid, xy, w, normal, now):
        self.id = tid
        self.sum_w = w
        self.sum_wxy = np.array(xy, dtype=float) * w
        self.axis_sum = np.zeros(2)
        self.side_vec = np.zeros(2)   # evidence for where the print faces (sum of sight directions)
        self.seen_vec = np.zeros(2)   # where we've mostly looked from
        self.front_vec = np.zeros(2)  # sum of sight directions of the views where the print was read
        self.logp = np.zeros(len(ALL_CLASSES))
        self.psum = np.zeros(len(ALL_CLASSES))   # sum of per-reading probabilities (read quality)
        self.n_class_obs = 0
        self.n_obs = 1
        self.n_back = 0
        self.first_seen = now
        self.last_seen = now
        self.inspected = False
        self.inspect_attempts = 0
        self.rechecked = False       # one extra look at a low-confidence card (or unsure star)
        self.sight_dirs = []       # unit vectors from target to robot at each sighting
        self.star_votes = {}       # SAFE cards: star colour -> votes ('none' = no star)
        if normal is not None:
            self.add_axis(normal, 1.0)

    def add_axis(self, normal, w):
        a = math.atan2(normal[1], normal[0])
        self.axis_sum += w * np.array([math.cos(2 * a), math.sin(2 * a)])

    @property
    def axis(self):
        """Unit vector along the board normal (sign arbitrary), or None."""
        if np.hypot(*self.axis_sum) < 1e-6:
            return None
        a = 0.5 * math.atan2(self.axis_sum[1], self.axis_sum[0])
        return np.array([math.cos(a), math.sin(a)])

    def read_from(self):
        """Unit vector: the side the print was read from (target -> robot), or None if never read."""
        n = float(np.hypot(*self.front_vec))
        return self.front_vec / n if n > 1e-6 else None

    @property
    def normal(self):
        """Best guess of the direction the PRINTED side faces, or None."""
        ax = self.axis
        if ax is None:
            return None
        e = float(np.dot(ax, self.side_vec))
        if abs(e) > 1e-6:
            return ax if e > 0 else -ax
        return ax if float(np.dot(ax, self.seen_vec)) >= 0 else -ax

    @property
    def xy(self):
        return self.sum_wxy / self.sum_w

    def probs(self):
        if self.n_class_obs == 0:
            return dict((c, 1.0 / len(ALL_CLASSES)) for c in ALL_CLASSES)
        l = self.logp - self.logp.max()
        p = np.exp(l)
        p /= p.sum()
        return dict(zip(ALL_CLASSES, p.tolist()))

    def best(self):
        pr = self.probs()
        c = max(pr, key=pr.get)
        return c, pr[c]

    def quality(self):
        """How sure the individual readings were about the winning class: their average probability
        for it (0..1). The combined posterior (best()) saturates after a few agreeing readings even when
        each was only 60% sure; this doesn't, so it decides which confirmed cards get a recheck."""
        if self.n_class_obs == 0:
            return 0.0
        c, _ = self.best()
        return float(self.psum[ALL_CLASSES.index(c)] / self.n_class_obs)

    def star(self, min_votes=2, min_share=0.2):
        """Star colour, or None if never read. A colour read at least min_votes times (and on at least
        min_share of the readings) beats 'none': a star is often missed further away (7 Dec: a green-star
        card read green 16 times at 1 m and 'none' 22 times at 2 m), but rarely seen where there is none."""
        if not self.star_votes:
            return None
        n = sum(self.star_votes.values())
        colours = dict((k, v) for k, v in self.star_votes.items() if k != 'none')
        if colours:
            c = max(colours, key=colours.get)
            if colours[c] >= min_votes and colours[c] >= min_share * n:
                return c
        return max(self.star_votes, key=self.star_votes.get)


class TargetTracker(object):
    def __init__(self, merge_radius=0.35, max_normal_diff_deg=60.0, accept_conf=0.7,
                 min_class_obs=3, sigma_a=0.03, sigma_b=0.01, view_distance=1.5,
                 max_inspect_attempts=3):
        self.merge_radius = merge_radius
        self.max_normal_cos = math.cos(math.radians(max_normal_diff_deg))
        self.accept_conf = accept_conf
        self.min_class_obs = min_class_obs
        self.sigma_a, self.sigma_b = sigma_a, sigma_b
        self.view_distance = view_distance
        self.max_inspect_attempts = max_inspect_attempts
        self.tracks = []
        self._next = 1

    # ------------------------------------------------------------------------------------
    @staticmethod
    def back_to_back(u, v):
        """Two read-from directions (unit vectors or None) on opposite sides of a board: different
        cards. 10 Dec: cards are fixed to the pieces, so a card's back is never seen; two read from
        opposite sides 0.12-0.23 m apart are two cards on the two faces of a thin box."""
        return u is not None and v is not None and float(np.dot(u, v)) < -0.3

    def different_faces(self, a, b):
        """Tracks a and b face clearly different ways (two faces of one piece): never one card."""
        if a.axis is not None and b.axis is not None and abs(float(np.dot(a.axis, b.axis))) < self.max_normal_cos:
            return True
        return self.back_to_back(a.read_from(), b.read_from())

    def _associate(self, xy, normal, sigma=0.0, read_sight=None):
        best, best_d = None, None
        gate = min(max(self.merge_radius, 2.0 * sigma), 0.8)
        for t in self.tracks:
            d = float(np.hypot(*(t.xy - xy)))
            if d > gate:
                continue
            if self.back_to_back(read_sight, t.read_from()):
                continue
            ax = t.axis
            if normal is not None and ax is not None:
                if abs(float(np.dot(normal, ax))) < self.max_normal_cos:
                    # facing directions too different: a different board (|cos| so that a
                    # front and a back view of the same board still match)
                    continue
            if best is None or d < best_d:
                best, best_d = t, d
        return best

    def add(self, now, xy, robot_xy, probs=None, normal=None, is_back=False, star=None):
        """Add one sighting.

        xy, robot_xy: odom frame. probs: dict class->prob (None if detect-only).
        normal: 2D unit vector of the board plane normal (either side), or None.
        is_back: the classifier saw the blank back of the board.
        star: star colour read on this sighting (SAFE cards), 'none' for no star, None = not read.
        """
        xy = np.asarray(xy, dtype=float)
        rxy = np.asarray(robot_xy, dtype=float)
        dist = float(np.hypot(*(xy - rxy)))
        sigma = self.sigma_a + self.sigma_b * dist * dist
        w = 1.0 / (sigma * sigma)
        if normal is not None:
            normal = np.asarray(normal, dtype=float)
            n = np.hypot(*normal)
            normal = normal / n if n > 1e-6 else None
        sight = (rxy - xy) / max(dist, 1e-6)
        read = probs is not None and not is_back
        t = self._associate(xy, normal, sigma, read_sight=sight if read else None)
        if t is None:
            t = Track(self._next, xy, 0.0, None, now)
            t.sum_wxy[:] = 0.0
            t.n_obs = 0
            self._next += 1
            self.tracks.append(t)
        t.sum_w += w
        t.sum_wxy += xy * w
        t.n_obs += 1
        t.last_seen = now
        if normal is not None:
            t.add_axis(normal, 1.0 / (1.0 + 0.3 * dist))
        ax = t.axis
        # edge-on views say nothing about which side we are looking at
        if ax is None or abs(float(np.dot(ax, sight))) > 0.35:
            t.seen_vec += sight
            if is_back:
                t.side_vec -= 3.0 * sight
                t.n_back += 1
            elif probs is not None:
                t.side_vec += sight
        t.sight_dirs.append(sight)
        if star and not is_back:
            t.star_votes[star] = t.star_votes.get(star, 0) + 1
        if read:
            t.front_vec += sight
        if probs is not None and not is_back:
            v = np.array([max(probs.get(c, 0.0), EPS) for c in ALL_CLASSES])
            v /= v.sum()
            t.logp += np.log(v)
            t.psum += v
            t.n_class_obs += 1
        return t

    def merge_close(self, radius=0.35):
        """Merge tracks that converged onto the same board (call every few seconds)."""
        merged = True
        while merged:
            merged = False
            for i in range(len(self.tracks)):
                for j in range(i + 1, len(self.tracks)):
                    a, b = self.tracks[i], self.tracks[j]
                    d = float(np.hypot(*(a.xy - b.xy)))
                    # never-read sightings of one card (from far away or the map difference) drift
                    # apart more than read ones: merge those a little more generously
                    r = max(radius, 0.5) if (a.n_class_obs == 0 and b.n_class_obs == 0) else radius
                    if d > r:
                        continue
                    if a.axis is not None and b.axis is not None and \
                            abs(float(np.dot(a.axis, b.axis))) < self.max_normal_cos:
                        continue
                    if self.back_to_back(a.read_from(), b.read_from()):
                        continue
                    keep, drop = (a, b) if a.n_obs >= b.n_obs else (b, a)
                    self._merge_into(keep, drop)
                    merged = True
                    break
                if merged:
                    break

    def _merge_into(self, keep, drop):
        keep.sum_w += drop.sum_w
        keep.sum_wxy += drop.sum_wxy
        keep.logp += drop.logp
        keep.psum += drop.psum
        keep.n_class_obs += drop.n_class_obs
        keep.n_obs += drop.n_obs
        keep.n_back += drop.n_back
        keep.first_seen = min(keep.first_seen, drop.first_seen)
        keep.sight_dirs += drop.sight_dirs
        keep.inspect_attempts = max(keep.inspect_attempts, drop.inspect_attempts)
        keep.rechecked = keep.rechecked or drop.rechecked
        keep.axis_sum += drop.axis_sum
        keep.side_vec += drop.side_vec
        keep.seen_vec += drop.seen_vec
        keep.front_vec += drop.front_vec
        for k, v in drop.star_votes.items():
            keep.star_votes[k] = keep.star_votes.get(k, 0) + v
        self.tracks.remove(drop)

    # ------------------------------------------------------------------------------------
    def confirmed(self, t):
        c, p = t.best()
        return t.n_class_obs >= self.min_class_obs and p >= self.accept_conf

    def is_target(self, t):
        c, _ = t.best()
        return c in TARGET_CLASSES

    def viewpoint(self, t, robot_xy=None):
        """Where to stand to read the board: view_distance in front of its printed face.
        Without a facing estimate, use the average direction we've seen it from."""
        if t.normal is not None:
            n = t.normal
        elif t.sight_dirs:
            n = np.mean(t.sight_dirs, axis=0)
            n /= max(np.hypot(*n), 1e-6)
        elif robot_xy is not None:
            n = np.asarray(robot_xy) - t.xy
            n /= max(np.hypot(*n), 1e-6)
        else:
            n = np.array([1.0, 0.0])
        return t.xy + self.view_distance * n, n

    def star_uncertain(self, t, min_votes=3, min_share=0.75):
        """SAFE card whose star colour isn't settled yet (it decides the exit)."""
        if t.best()[0] != 'SAFE':
            return False
        n = sum(t.star_votes.values())
        if n < min_votes:
            return True
        colours = [v for k, v in t.star_votes.items() if k != 'none']
        if t.star() not in (None, 'none'):
            # settled when the colours agree among themselves ('none' readings are just misses)
            return max(colours) < min_share * sum(colours)
        return max(t.star_votes.values()) < min_share * n

    def revisit_dir(self, t, offsets_deg=(0, 35, -35, 60, -60)):
        """Direction (unit vector from the card) to look at it from next time, as far as possible
        from the directions it has already been seen from (a different view fixes most bad reads:
        glare, a steep angle, something in the way). If we know which side is printed, stay in front
        of it (straight-on wins ties); if not (never read, no back seen), any side, the unseen first."""
        _, n = self.viewpoint(t)
        base = math.atan2(n[1], n[0])
        if t.n_class_obs == 0 and t.n_back == 0:
            offsets_deg = (180, 0, 90, -90, 135, -135, 45, -45)
        seen = [math.atan2(d[1], d[0]) for d in t.sight_dirs[-60:]]
        best, best_score = None, None
        for k, off in enumerate(offsets_deg):
            a = base + math.radians(off)
            gap = min([abs(math.atan2(math.sin(a - b), math.cos(a - b))) for b in seen] or [math.pi])
            score = round(math.degrees(gap) / 15.0) - 0.01 * k      # 15-degree steps, then prefer order
            if best is None or score > best_score:
                best, best_score = a, score
        return np.array([math.cos(best), math.sin(best)])

    def mission_candidates(self, good_conf=0.8, recheck=True, min_obs=3):
        """What the mission may go and look at:
          'unread'  - seen but not confirmed yet (and not given up on)
          'recheck' - confirmed, but below good_conf, or a SAFE card with an unsure star; once only.
        Each: {id, x, y, nx, ny (direction to look from next: untried), fnx, fny (straight in front of
        the printed face), kind, conf}."""
        out = []
        for t in self.inspect_candidates():
            if t.best()[0] == 'NOT_TARGET' and t.n_class_obs > 0:
                continue
            if t.n_obs < min_obs:
                continue            # a one-off sighting (noise) is not worth a trip
            n = self.revisit_dir(t)
            _, f = self.viewpoint(t)
            out.append({'id': t.id, 'x': float(t.xy[0]), 'y': float(t.xy[1]), 'nx': float(n[0]),
                        'ny': float(n[1]), 'fnx': float(f[0]), 'fny': float(f[1]),
                        'kind': 'unread', 'conf': float(t.best()[1])})
        if recheck:
            for t in self.tracks:
                if t.rechecked or not self.confirmed(t) or not self.is_target(t):
                    continue
                conf = t.quality()
                if conf >= good_conf and not self.star_uncertain(t):
                    continue
                n = self.revisit_dir(t)
                _, f = self.viewpoint(t)
                out.append({'id': t.id, 'x': float(t.xy[0]), 'y': float(t.xy[1]), 'nx': float(n[0]),
                            'ny': float(n[1]), 'fnx': float(f[0]), 'fny': float(f[1]),
                            'kind': 'recheck', 'conf': float(conf)})
        return out

    def apply_feedback(self, fb, max_attempts=2):
        """Mission feedback after a look: {'id', 'result', 'kind'}."""
        t = self.get(fb['id'])
        if t is None:
            return
        if fb.get('kind') == 'recheck':
            t.rechecked = True
            return
        t.inspect_attempts += 1
        if fb['result'] == 'classified' or t.inspect_attempts >= max_attempts:
            t.inspected = True

    def n_confirmed(self):
        return sum(1 for t in self.tracks if self.confirmed(t) and self.is_target(t))

    def enforce_count(self, expected):
        """More classified cards than the course has: some are the same card counted twice (drift,
        noisy far sightings). Merge close tracks of the SAME class until the count fits (cards of
        different classes can stand 0.5 m apart, so those are never merged here)."""
        if not expected:
            return
        for r in (0.5, 0.7):
            cls = [t for t in self.tracks if t.n_class_obs > 0 and self.is_target(t)]
            if len(cls) <= expected:
                return
            merged = True
            while merged:
                merged = False
                for i, a in enumerate(cls):
                    for b in cls[i + 1:]:
                        if a.best()[0] == b.best()[0] and float(np.hypot(*(a.xy - b.xy))) <= r and \
                                not self.different_faces(a, b):
                            self._merge_into(a, b) if a.n_obs >= b.n_obs else self._merge_into(b, a)
                            cls = [t for t in self.tracks if t.n_class_obs > 0 and self.is_target(t)]
                            merged = True
                            break
                    if merged:
                        break

    def inspect_candidates(self):
        out = []
        for t in self.tracks:
            if t.inspected or self.confirmed(t):
                continue
            if t.inspect_attempts >= self.max_inspect_attempts:
                continue
            out.append(t)
        return out

    def get(self, tid):
        for t in self.tracks:
            if t.id == tid:
                return t
        return None

    def summary(self, to_arena=None):
        rows = []
        for t in self.tracks:
            c, p = t.best()
            if t.n_class_obs == 0:
                c, p = 'UNKNOWN', 0.0          # seen but never classified
            x, y = t.xy
            if to_arena is not None:
                x, y = to_arena(x, y)
            rows.append({
                'id': t.id, 'class': c, 'confidence': round(float(p), 3),
                'confirmed': bool(self.confirmed(t)), 'x': round(float(x), 2), 'y': round(float(y), 2),
                'n_obs': t.n_obs, 'n_class_obs': t.n_class_obs, 'first_seen': round(t.first_seen, 1),
                'inspected': t.inspected, 'star': t.star() if c == 'SAFE' else None,
                'quality': round(t.quality(), 3), 'rechecked': t.rechecked,
            })
        return rows

    def answer(self, to_frame=None, n=12, min_obs=3, dedupe=0.6):
        """The answer list the judges read: at most n entries (only the first N count), best first.
          1. confirmed target cards, highest reading quality first;
          2. then cards read but not confirmed yet, most likely class first (no penalty for a wrong
             class, and the position still earns its points);
          3. then cards seen (n_obs >= min_obs) but never read: the position can still score, so they
             are listed with a guessed class (the class with the fewest entries so far).
        Entries closer than `dedupe` m to a better one are dropped (one entry per card).
        Each entry: {id, x, y, class, confidence, confirmed, quality, rank, facing}; facing = the
        direction the print faces (unit vector, tracker frame, not turned by to_frame) or None."""
        conf, read, seen = [], [], []
        for t in self.tracks:
            c, p = t.best()
            if t.n_class_obs > 0 and not self.is_target(t):
                continue
            if t.n_class_obs > 0 and self.confirmed(t):
                conf.append((-t.quality(), -p, t))
            elif t.n_class_obs > 0:
                read.append((-p, -t.n_class_obs, t))
            elif t.n_obs >= min_obs and t.n_back == 0:
                seen.append((-t.n_obs, t.id, t))
        out = []
        counts = dict((c, 0) for c in TARGET_CLASSES)
        for group, guess in ((sorted(conf, key=lambda e: e[:2]), False),
                             (sorted(read, key=lambda e: e[:2]), False),
                             (sorted(seen, key=lambda e: e[:2]), True)):
            for e in group:
                if len(out) >= n:
                    break
                t = e[-1]
                # 10 Dec: a piece can carry cards on several faces: only a card facing the same way
                # is the same card
                if any(float(np.hypot(*(t.xy - np.array(o['_xy'])))) < dedupe and
                       not self.different_faces(t, o['_t']) for o in out):
                    continue
                if guess:
                    c, p = min(TARGET_CLASSES, key=lambda k: (counts[k], TARGET_CLASSES.index(k))), 0.0
                else:
                    c, p = t.best()
                counts[c] += 1
                x, y = t.xy
                if to_frame is not None:
                    x, y = to_frame(x, y)
                out.append({'id': t.id, 'x': round(float(x), 2), 'y': round(float(y), 2), 'class': c,
                            'confidence': round(float(p), 3), 'confirmed': bool(self.confirmed(t)),
                            'quality': round(t.quality(), 3), 'guessed': guess, 'star': t.star(),
                            'facing': None if t.normal is None else (float(t.normal[0]), float(t.normal[1])),
                            '_xy': (float(t.xy[0]), float(t.xy[1])), '_t': t})
        for i, o in enumerate(out):
            o['rank'] = i + 1
            del o['_xy'], o['_t']
        return out

    def allowed_exits(self):
        """Star colours of confirmed SAFE cards = the exits we may use."""
        out = set()
        for t in self.tracks:
            if self.confirmed(t) and t.best()[0] == 'SAFE':
                st = t.star()
                if st and st != 'none':
                    out.add(st)
        return sorted(out)
