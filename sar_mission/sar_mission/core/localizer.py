"""Scan-to-map localization (particle filter, as in our HW4 MCL) against the saved course map.

Why: ZED visual-inertial odometry drifts ~1% of the distance driven, and RTAB-Map's visual
relocalization is unreliable here (repeating floor tiles). The walls and fixed obstacles don't
move, so matching the depth pseudo-scan against the saved map pulls the drift back.

Robust to a rebuilt course: each beam is scored with a mixture
    p(beam) = z_hit * N(dist_to_nearest_mapped_obstacle; 0, sigma_hit) + z_rand / max_range
so beams that hit something the map doesn't have (the cards, a box that moved 30 cm) count as
'unexplained' instead of dragging the estimate towards a wrong pose. A few shifted pieces are
outvoted by the many walls and obstacles that are where the map says.

Frames: particles live in the ARENA frame. The rest of the stack works in the odom (start) frame,
so MapLocalizer also keeps a smoothed correction `C` such that corrected_odom_pose = C o raw_odom_pose.
The correction moves at most max_step metres / max_turn radians per update, so it never looks like
a pose jump to the mission's jump guard.
"""
import math

import numpy as np

from .geometry import Pose2D, wrap


def compose(a, b):
    """a o b for planar poses."""
    c, s = math.cos(a.yaw), math.sin(a.yaw)
    return Pose2D(a.x + c * b.x - s * b.y, a.y + s * b.x + c * b.y, wrap(a.yaw + b.yaw))


def inverse(a):
    c, s = math.cos(a.yaw), math.sin(a.yaw)
    return Pose2D(-(c * a.x + s * a.y), -(-s * a.x + c * a.y), wrap(-a.yaw))


def relative(a, b):
    """Pose of b expressed in a's frame (a^-1 o b)."""
    return compose(inverse(a), b)


class LocalizerParams(object):
    def __init__(self, **kw):
        self.n_particles = 300
        self.init_xy_std = 0.10          # how far off the start mark the car may be placed (1 sigma)
        self.init_yaw_std = math.radians(3.0)
        self.alpha_trans = 0.08          # motion noise: fraction of distance driven
        self.alpha_rot = 0.08            # fraction of the turn
        self.alpha_drift = math.radians(1.0)   # extra yaw noise per metre (wonky steering)
        self.min_xy_noise = 0.005
        self.sigma_hit = 0.12
        self.z_hit = 0.75
        self.max_range = 4.5
        self.beam_step = 2               # use every k-th beam
        self.temperature = 8.0           # beams are correlated: soften the product of likelihoods
        self.update_dist = 0.12          # only correct after moving this much (or turning update_angle)
        self.update_angle = math.radians(4.0)
        self.resample_neff = 0.5
        self.max_step = 0.04             # m of correction change per update
        self.max_turn = math.radians(0.8)
        self.max_spread = 0.35           # don't apply corrections while the particles disagree this much
        self.min_explained = 0.35        # ...or when fewer than this fraction of beams match the map
        self.jump_threshold = 0.3        # raw odom jump (tracking lost / ZED relocalized) -> re-spread
        self.jump_speed = 1.0            # m/s allowed between odom messages (a late one is not a jump)
        # 11 Dec: the car can't be outside the court. On 10 Dec (15:30) the estimate sat up to 1.4 m past
        # the south wall for minutes (while "holding", the ZED drift carried the held correction through
        # the wall) and the car reversed into the real wall for a minute. keep_inside: the published pose
        # is kept inside_margin m inside the walls (only what is published: the correction itself is not
        # changed, so a heading error isn't "fixed" by a wrong sideways shift). inside_particles: the
        # particles too.
        self.keep_inside = False
        self.inside_particles = False
        self.inside_margin = 0.05
        for k, v in kw.items():
            if not hasattr(self, k):
                raise AttributeError('unknown localizer param %s' % k)
            setattr(self, k, v)


class MapLocalizer(object):
    def __init__(self, prior_map, arena, params=None, rng=None):
        """prior_map: core.prior_map.PriorMap (arena frame). arena: geometry.ArenaFrame of this run."""
        self.map = prior_map
        self.arena = arena
        self.p = params or LocalizerParams()
        self.rng = rng if rng is not None else np.random.RandomState(0)
        self.P = None                      # particles (N, 3): x, y, yaw in the arena frame
        self.w = None
        self.last_raw = None               # raw odom pose at the last predict()
        self.last_update_raw = None        # raw odom pose at the last scan correction
        self.C = Pose2D(0.0, 0.0, 0.0)     # smoothed correction in the odom frame
        self.status = {'state': 'init'}
        _ = self.map.dist                  # build the distance field now, not during the run

    # ------------------------------------------------------------------------------------
    def reset(self, arena_pose, xy_std=None, yaw_std=None):
        p = self.p
        n = p.n_particles
        xy_std = p.init_xy_std if xy_std is None else xy_std
        yaw_std = p.init_yaw_std if yaw_std is None else yaw_std
        self.P = np.empty((n, 3))
        self.P[:, 0] = arena_pose.x + self.rng.normal(0, xy_std, n)
        self.P[:, 1] = arena_pose.y + self.rng.normal(0, xy_std, n)
        self.P[:, 2] = arena_pose.yaw + self.rng.normal(0, yaw_std, n)
        self.w = np.full(n, 1.0 / n)

    def start(self, raw_odom_pose):
        """Call once at the start of the run, with the car on its taped start mark."""
        self.last_raw = Pose2D(raw_odom_pose.x, raw_odom_pose.y, raw_odom_pose.yaw)
        self.last_update_raw = self.last_raw
        self.reset(self.raw_to_arena(raw_odom_pose))
        self.status = {'state': 'tracking'}

    def raw_to_arena(self, raw):
        """Arena pose of a raw odom pose using the current correction."""
        c = self.corrected(raw)
        ax, ay = self.arena.to_arena(c.x, c.y)
        return Pose2D(ax, ay, self.arena.yaw_to_arena(c.yaw))

    # ------------------------------------------------------------------------------------
    def predict(self, raw, t=None):
        """Move the particles by the odometry increment since the last call."""
        if self.P is None:
            self.start(raw)
            self.last_t = t
            return
        d = relative(self.last_raw, raw)
        jump = math.hypot(d.x, d.y)
        self.last_raw = Pose2D(raw.x, raw.y, raw.yaw)
        p = self.p
        n = len(self.P)
        last_t, self.last_t = getattr(self, 'last_t', None), t
        dt = 0.0 if (t is None or last_t is None) else min(max(t - last_t, 0.0), 2.0)
        if jump > p.jump_threshold + p.jump_speed * dt:
            # odometry jumped (tracking lost or the ZED relocalized itself): don't trust the jump,
            # spread the particles around where we were and let the scans decide
            self.P[:, :2] += self.rng.normal(0, 0.25, (n, 2))
            self.P[:, 2] += self.rng.normal(0, math.radians(5), n)
            self.status['last_jump'] = round(jump, 2)
            return
        dist = math.hypot(d.x, d.y)
        sx = p.alpha_trans * abs(d.x) + p.min_xy_noise
        sy = p.alpha_trans * abs(d.y) + 0.3 * p.alpha_trans * dist + p.min_xy_noise
        syaw = p.alpha_rot * abs(d.yaw) + p.alpha_drift * dist + math.radians(0.05)
        lx = d.x + self.rng.normal(0, sx, n)
        ly = d.y + self.rng.normal(0, sy, n)
        dyaw = d.yaw + self.rng.normal(0, syaw, n)
        c, s = np.cos(self.P[:, 2]), np.sin(self.P[:, 2])
        self.P[:, 0] += c * lx - s * ly
        self.P[:, 1] += s * lx + c * ly
        self.P[:, 2] = (self.P[:, 2] + dyaw + np.pi) % (2 * np.pi) - np.pi
        if p.inside_particles:
            m = p.inside_margin
            np.clip(self.P[:, 0], m, self.arena.size_x - m, out=self.P[:, 0])
            np.clip(self.P[:, 1], m, self.arena.size_y - m, out=self.P[:, 1])

    def needs_update(self, raw):
        if self.last_update_raw is None:
            return True
        d = relative(self.last_update_raw, raw)
        return math.hypot(d.x, d.y) > self.p.update_dist or abs(d.yaw) > self.p.update_angle

    def correct(self, raw, scan, sensor_offset=(0.2, 0.0)):
        """Weight the particles by how well `scan` (taken at raw odom pose `raw`, sensor mounted at
        sensor_offset in the robot frame) fits the map, resample, and update the correction."""
        if self.P is None:
            self.start(raw)
        p = self.p
        self.last_update_raw = Pose2D(raw.x, raw.y, raw.yaw)
        ang = scan.angles()[::p.beam_step]
        rng_ = np.asarray(scan.ranges, dtype=float)[::p.beam_step]
        ok = np.isfinite(rng_) & (rng_ > scan.range_min) & (rng_ < min(p.max_range, scan.range_max - 0.05))
        if np.count_nonzero(ok) < 8:
            self.status.update(state='too few beams', beams=int(np.count_nonzero(ok)))
            return False
        ang, rng_ = ang[ok], rng_[ok]
        ox, oy = sensor_offset
        # beam end points in each particle's frame -> arena
        bx = ox + rng_ * np.cos(ang)            # (B,)
        by = oy + rng_ * np.sin(ang)
        c, s = np.cos(self.P[:, 2])[:, None], np.sin(self.P[:, 2])[:, None]
        ex = self.P[:, 0:1] + c * bx[None, :] - s * by[None, :]
        ey = self.P[:, 1:2] + s * bx[None, :] + c * by[None, :]
        d = self.map.dist_at(ex, ey)            # (N, B)
        lik = p.z_hit * np.exp(-0.5 * (d / p.sigma_hit) ** 2) + (1.0 - p.z_hit) / p.max_range
        with np.errstate(divide='ignore'):
            logw = np.log(np.maximum(lik, 1e-12)).sum(axis=1) / p.temperature
            logw += np.log(np.maximum(self.w, 1e-300))
        logw = np.nan_to_num(logw, nan=-1e9, neginf=-1e9)
        logw -= logw.max()
        w = np.exp(logw)
        w /= w.sum()
        self.w = w
        neff = 1.0 / np.sum(w * w)
        if neff < p.resample_neff * len(w):
            self._resample()
        est = self.estimate()
        # how much of the scan the map explains at the estimate (rebuilt course / lost?)
        ce, se = math.cos(est.yaw), math.sin(est.yaw)
        x_e = est.x + ce * bx - se * by
        y_e = est.y + se * bx + ce * by
        explained = float(np.mean(self.map.dist_at(x_e, y_e) < 2.0 * p.sigma_hit))
        spread = self.spread()
        good = spread < p.max_spread and explained >= p.min_explained
        if good:
            self._move_correction(raw, est)
        self.status = {'state': 'tracking' if good else 'holding', 'spread': round(spread, 3),
                       'explained': round(explained, 2), 'neff': int(neff),
                       'x': round(est.x, 2), 'y': round(est.y, 2), 'yaw_deg': round(math.degrees(est.yaw), 1),
                       'corr_x': round(self.C.x, 3), 'corr_y': round(self.C.y, 3),
                       'corr_yaw_deg': round(math.degrees(self.C.yaw), 2)}
        if self.p.keep_inside:
            self.status['pulled_inside'] = getattr(self, 'n_pulled', 0)
        return good

    def correct_zones(self, raw, obs, outlines, sigma=0.08, gate=0.6, min_points=15, min_on=0.5,
                      max_points=60):
        """Weight the particles by floor points of corner-zone colours (core/zone_landmarks.py).

        obs: colour -> (M, 2) points in the car frame at raw odom pose `raw`. outlines: ZoneOutlines.
        Returns {colour: (points used, fraction on the outline)} for the colours used ({} = none)."""
        from .zone_landmarks import to_arena, usable_points
        if self.P is None:
            return {}
        p = self.p
        est = self.estimate()
        some = self.P[::max(1, len(self.P) // 60)]            # likely poses, to judge if it is tape at all
        logl = np.zeros(len(self.P))
        used = {}
        for colour, pts in obs.items():
            pts = np.asarray(pts, dtype=float).reshape(-1, 2)
            keep, on = usable_points(outlines, colour, pts, (est.x, est.y, est.yaw), poses=some, gate=gate,
                                     min_points=min_points, min_on=min_on)
            if keep is None:
                continue
            if len(keep) > max_points:
                keep = keep[np.linspace(0, len(keep) - 1, max_points).astype(int)]
            X, Y = to_arena(self.P, keep)                       # (N, M)
            d = np.minimum(outlines.dist(colour, X, Y), gate)   # a point off the tape costs at most `gate`
            lik = p.z_hit * np.exp(-0.5 * (d / sigma) ** 2) + (1.0 - p.z_hit) / p.max_range
            logl += np.log(np.maximum(lik, 1e-12)).sum(axis=1) / p.temperature
            used[colour] = (len(keep), round(on, 2))
        if not used:
            return {}
        with np.errstate(divide='ignore'):
            logw = logl + np.log(np.maximum(self.w, 1e-300))
        logw = np.nan_to_num(logw, nan=-1e9, neginf=-1e9)
        logw -= logw.max()
        w = np.exp(logw)
        self.w = w / w.sum()
        if 1.0 / np.sum(self.w * self.w) < p.resample_neff * len(self.w):
            self._resample()
        est = self.estimate()
        if self.spread() < p.max_spread:
            self._move_correction(raw, est)
        self.status['zones'] = dict((c, list(v)) for c, v in used.items())
        return used

    def _resample(self):
        n = len(self.w)
        positions = (self.rng.rand() + np.arange(n)) / n
        idx = np.searchsorted(np.cumsum(self.w), positions)
        idx = np.minimum(idx, n - 1)
        self.P = self.P[idx].copy()
        self.w = np.full(n, 1.0 / n)

    def estimate(self):
        w = self.w
        x = float(np.sum(w * self.P[:, 0]))
        y = float(np.sum(w * self.P[:, 1]))
        yaw = math.atan2(float(np.sum(w * np.sin(self.P[:, 2]))), float(np.sum(w * np.cos(self.P[:, 2]))))
        return Pose2D(x, y, yaw)

    def spread(self):
        w = self.w
        mx, my = np.sum(w * self.P[:, 0]), np.sum(w * self.P[:, 1])
        return float(math.sqrt(np.sum(w * ((self.P[:, 0] - mx) ** 2 + (self.P[:, 1] - my) ** 2))))

    def _move_correction(self, raw, est_arena):
        """Move C towards the value that makes C o raw land on the estimate, rate-limited."""
        ox, oy = self.arena.to_odom(est_arena.x, est_arena.y)
        target_pose = Pose2D(ox, oy, self.arena.yaw_to_odom(est_arena.yaw))
        target_C = compose(target_pose, inverse(raw))
        p = self.p
        dyaw = wrap(target_C.yaw - self.C.yaw)
        dyaw = max(-p.max_turn, min(p.max_turn, dyaw))
        new_yaw = wrap(self.C.yaw + dyaw)
        # translation that keeps the CURRENT car position consistent with the new yaw, then step
        c, s = math.cos(new_yaw), math.sin(new_yaw)
        tx = target_pose.x - (c * raw.x - s * raw.y)
        ty = target_pose.y - (s * raw.x + c * raw.y)
        dx, dy = tx - self.C.x, ty - self.C.y
        dd = math.hypot(dx, dy)
        if dd > p.max_step:
            dx, dy = dx * p.max_step / dd, dy * p.max_step / dd
        self.C = Pose2D(self.C.x + dx, self.C.y + dy, new_yaw)

    def corrected(self, raw):
        """Corrected pose in the odom (start) frame: what every other node should use.
        keep_inside: a pose outside the court is published just inside it: the car is where the walls
        stopped it, not past them (the correction itself is left alone)."""
        pose = compose(self.C, raw)
        if not self.p.keep_inside:
            return pose
        ax, ay = self.arena.to_arena(pose.x, pose.y)
        m = self.p.inside_margin
        cx = min(max(ax, m), self.arena.size_x - m)
        cy = min(max(ay, m), self.arena.size_y - m)
        if cx == ax and cy == ay:
            return pose
        ox, oy = self.arena.to_odom(cx, cy)
        self.n_pulled = getattr(self, 'n_pulled', 0) + 1
        return Pose2D(ox, oy, pose.yaw)

    def set_pose(self, raw, arena_pose, xy_std=0.05, yaw_std=math.radians(2.0)):
        """The car is at arena_pose (e.g. from fit_start_pose while it stands still): particles there,
        and the correction set at once (not rate-limited), so corrected(raw) lands on it."""
        self.reset(arena_pose, xy_std, yaw_std)
        ox, oy = self.arena.to_odom(arena_pose.x, arena_pose.y)
        self.C = compose(Pose2D(ox, oy, self.arena.yaw_to_odom(arena_pose.yaw)), inverse(raw))
        self.last_raw = Pose2D(raw.x, raw.y, raw.yaw)
        self.last_update_raw = self.last_raw


def fit_start_pose(prior_map, scans, nominal, sensor_offset=(0.0, 0.0), xy_range=0.45, xy_step=0.05,
                   yaw_range_deg=10.0, yaw_step_deg=2.0, sigma=0.15, max_range=4.0, max_beams=400):
    """Where is the car, near its start mark, while it stands still? Grid search of (x, y, yaw) around
    `nominal` (arena frame) for the pose where most beams of `scans` land on the map.
    4 Dec: at every SW start the scans fitted the map best ~0.2 m nearer the south wall and ~0.15 m
    further back than the mark (the car is placed by eye; the mark spread was +-0.15 m), and the
    localizer then pulled the pose 0.2 m sideways in the first 2 s of driving. Returns
    (best Pose2D, its fraction of beams within sigma of the map, the nominal pose's fraction)."""
    beams = []
    for scan in scans:
        ang = scan.angles()
        r = np.asarray(scan.ranges, dtype=float)
        ok = np.isfinite(r) & (r > scan.range_min) & (r < min(max_range, scan.range_max - 0.05))
        beams.append(np.stack([sensor_offset[0] + r[ok] * np.cos(ang[ok]),
                               sensor_offset[1] + r[ok] * np.sin(ang[ok])], axis=1))
    if not beams:
        return None, 0.0, 0.0
    B = np.concatenate(beams, axis=0)
    if len(B) < 20:
        return None, 0.0, 0.0
    if len(B) > max_beams:
        # 7 Dec on the Jetson: all beams of 12 scans x 4 corners took ~3 s and stalled /sar/odom
        B = B[np.linspace(0, len(B) - 1, max_beams).astype(int)]

    def search(cx, cy, cyaw, rng, step, yrng, ystep):
        offs = np.arange(-rng, rng + 1e-9, step)
        gx, gy = np.meshgrid(offs, offs, indexing='ij')
        gx, gy = gx.ravel() + cx, gy.ravel() + cy
        best = (-1.0, None, 0.0)
        for dyaw in np.arange(-yrng, yrng + 1e-9, ystep):
            yaw = cyaw + math.radians(dyaw)
            c, s = math.cos(yaw), math.sin(yaw)
            ex = c * B[:, 0] - s * B[:, 1]
            ey = s * B[:, 0] + c * B[:, 1]
            d = prior_map.dist_at(gx[:, None] + ex[None, :], gy[:, None] + ey[None, :])
            # rank by a smooth score (how close the beams land), so a plateau of poses that all have every
            # beam within sigma still has one best; report the plain fraction within sigma
            soft = np.exp(-0.5 * (d / (0.5 * sigma)) ** 2).mean(axis=1)
            i = int(np.argmax(soft))
            if soft[i] > best[0]:
                best = (float(soft[i]), Pose2D(gx[i], gy[i], yaw), float((d[i] < sigma).mean()))
        return best

    # coarse grid over the whole range, then fine round the best coarse pose
    coarse = search(nominal.x, nominal.y, nominal.yaw, xy_range, 2 * xy_step, yaw_range_deg, 2 * yaw_step_deg)
    p = coarse[1]
    best = search(p.x, p.y, p.yaw, 2 * xy_step, xy_step, 2 * yaw_step_deg, yaw_step_deg)
    if coarse[0] > best[0]:
        best = coarse
    c, s = math.cos(nominal.yaw), math.sin(nominal.yaw)
    d0 = prior_map.dist_at(nominal.x + c * B[:, 0] - s * B[:, 1], nominal.y + s * B[:, 0] + c * B[:, 1])
    nom_score = float((np.asarray(d0) < sigma).mean())
    return best[1], best[2], nom_score


def find_start_corner(prior_map, scans, marks, sensor_offset=(0.0, 0.0), xy_range=0.45, yaw_range_deg=12.0,
                      min_fit=0.6, min_lead=0.1):
    """start_corner:=auto: which start mark do still scans fit best, and where exactly is the car?
    marks: {corner: start pose (arena frame)}. Returns (corner, pose, fraction, sure, {corner: fraction}):
    sure = the best fit explains >= min_fit of the beams and beats the next corner by >= min_lead (the
    walls alone look the same from opposite corners; the pieces tell them apart)."""
    fits = {}
    for corner, mark in marks.items():
        p, best, nom = fit_start_pose(prior_map, scans, mark, sensor_offset, xy_range=xy_range,
                                      yaw_range_deg=yaw_range_deg)
        fits[corner] = (p, best, nom)
    if not fits:
        return None, None, 0.0, False, {}
    order = sorted(fits, key=lambda c: -fits[c][1])
    c = order[0]
    second = fits[order[1]][1] if len(order) > 1 else 0.0
    p, best, _ = fits[c]
    sure = p is not None and best >= min_fit and best - second >= min_lead
    return c, p, best, sure, dict((k, round(v[1], 3)) for k, v in fits.items())


def start_corner_scores(prior_map, arena_size, scan, inset=0.75, heading='edge', sensor_offset=(0.2, 0.0),
                        sigma=0.12, max_range=4.5, xy=(-0.2, 0.0, 0.2), yaw_deg=(-6.0, -3.0, 0.0, 3.0, 6.0)):
    """Before the car moves: how well does this scan fit the map from each corner's start mark?
    Returns {corner: fraction of beams the map explains} (best over small offsets around each mark,
    since the car is never exactly on it). With only the walls, SW/NE (and SE/NW) look the same."""
    from .geometry import start_pose_from_corner
    ang = scan.angles()
    r = np.asarray(scan.ranges, dtype=float)
    ok = np.isfinite(r) & (r > scan.range_min) & (r < min(max_range, scan.range_max - 0.05))
    if np.count_nonzero(ok) < 8:
        return {}
    ang, r = ang[ok], r[ok]
    bx = sensor_offset[0] + r * np.cos(ang)
    by = sensor_offset[1] + r * np.sin(ang)
    out = {}
    for corner in ('SW', 'SE', 'NE', 'NW'):
        s = start_pose_from_corner(corner, arena_size, inset, heading)
        best = 0.0
        for dx in xy:
            for dy in xy:
                for dyaw in yaw_deg:
                    yaw = s.yaw + math.radians(dyaw)
                    c, sn = math.cos(yaw), math.sin(yaw)
                    ex = s.x + dx + c * bx - sn * by
                    ey = s.y + dy + sn * bx + c * by
                    best = max(best, float(np.mean(prior_map.dist_at(ex, ey) < 2.0 * sigma)))
        out[corner] = round(best, 3)
    return out
