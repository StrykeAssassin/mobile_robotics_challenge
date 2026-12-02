"""Depth image -> floor plane -> obstacle pseudo-scan (the car has no LiDAR).

Camera optical frame (ZED, 'RDF'): x right, y down, z forward.
Floor plane: n . p + d = 0 with n pointing UP (so height above floor h = n . p + d).
floor_mode "fixed" (fixed_floor_plane) skips the fit: on glossy floors the depth is mostly
reflections and the fit locks onto a wrong plane.
Why fit the floor every frame instead of using a fixed camera height: the car pitches when it
accelerates and brakes, and a fixed height would turn the far floor into a wall of 'obstacles'.
The minimum obstacle height grows with range because stereo depth noise grows with range.
"""
import math

import numpy as np


def depth_to_points(depth, fx, fy, cx, cy, step=4, max_range=6.0):
    """Back-project a depth image (metres, NaN/0 = no data) on a subsampled pixel grid.

    Returns pts (N, 3) in the optical frame, the (v, u) pixel coords of each point, and a boolean
    image of missing-depth pixels on the same subsampled grid.
    """
    d = depth[::step, ::step].astype(np.float32)
    vv, uu = np.mgrid[0:depth.shape[0]:step, 0:depth.shape[1]:step]
    measured = np.isfinite(d) & (d > 0.05)
    valid = measured & (d < max_range)
    z = d[valid]
    u = uu[valid].astype(np.float32)
    v = vv[valid].astype(np.float32)
    x = (u - cx) * z / fx
    y = (v - cy) * z / fy
    # 'missing' = no depth at all. Depth beyond max_range is a real (far) measurement, not a hole:
    # counting it as missing made every bearing that looks down a long court read "unknown" (1 Dec).
    return np.stack([x, y, z], axis=1), np.stack([v, u], axis=1), ~measured, (vv, uu)


def fit_plane_lsq(pts):
    c = pts.mean(axis=0)
    _, _, vt = np.linalg.svd(pts - c, full_matrices=False)
    n = vt[2]
    return n, -float(np.dot(n, c))


def fit_floor(pts, cam_height=0.25, prior_normal=(0.0, -1.0, 0.0), iters=60, inlier_tol=0.025,
              max_tilt_deg=20.0, max_height_err=0.15, rng=None, min_inliers=80):
    """RANSAC floor fit with a prior: the normal must be within max_tilt_deg of 'up' and the
    camera height within max_height_err of cam_height. Returns (n, d, inlier_fraction) or None."""
    if pts.shape[0] < min_inliers:
        return None
    rng = rng if rng is not None else np.random.RandomState(0)
    prior = np.asarray(prior_normal, dtype=float)
    # floor candidates: points below the camera (y > 0 in optical) and within 4 m
    cand = pts[(pts[:, 1] > 0.3 * cam_height) & (pts[:, 2] < 4.0)]
    if cand.shape[0] < min_inliers:
        return None
    if cand.shape[0] > 3000:
        cand = cand[rng.choice(cand.shape[0], 3000, replace=False)]
    cos_tilt = math.cos(math.radians(max_tilt_deg))
    best = None
    for _ in range(iters):
        s = cand[rng.choice(cand.shape[0], 3, replace=False)]
        n = np.cross(s[1] - s[0], s[2] - s[0])
        nn = np.linalg.norm(n)
        if nn < 1e-9:
            continue
        n /= nn
        if np.dot(n, prior) < 0:
            n = -n
        if np.dot(n, prior) < cos_tilt:
            continue
        d = -float(np.dot(n, s[0]))
        if abs(d - cam_height) > max_height_err:
            continue
        inl = np.abs(cand @ n + d) < inlier_tol
        k = int(inl.sum())
        if best is None or k > best[0]:
            best = (k, inl)
    if best is None or best[0] < min_inliers:
        return None
    n, d = fit_plane_lsq(cand[best[1]])
    if np.dot(n, prior) < 0:
        n, d = -n, -d
    return n, d, best[0] / float(cand.shape[0])


def fixed_floor_plane(cam_height, pitch_deg=0.0, roll_deg=0.0):
    """Floor plane from the measured camera pose, no fit (glossy floors defeat the fit).

    pitch_deg: same sign as /sar/floor 'pitch_deg' and REP-103: NEGATIVE = nose UP.
    roll_deg: REP-103: POSITIVE = right side DOWN. tools/imu_tilt.py prints both.
    Returns (n, d) in the optical frame, n pointing up, d = camera height.
    """
    b, r = math.radians(pitch_deg), math.radians(roll_deg)
    n = np.array([-math.sin(r) * math.cos(b), -math.cos(r) * math.cos(b), -math.sin(b)])
    return n, float(cam_height)


def tilt_from_quaternion(x, y, z, w):
    """IMU orientation (ROS, gravity-referenced) -> (pitch_deg, roll_deg) in the same convention as
    camera_pitch_deg / camera_roll_deg (NEGATIVE pitch = nose UP, POSITIVE roll = right side DOWN).
    2 Dec bag: the ZED's quaternion gives pitch -5.73 at rest, the accelerometer calibration -5.6."""
    pitch = math.degrees(math.asin(max(-1.0, min(1.0, 2.0 * (w * y - z * x)))))
    roll = math.degrees(math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y)))
    return pitch, roll


class TiltBuffer(object):
    """Recent IMU tilts, looked up by time: the floor plane for a depth frame comes from the camera's
    pitch and roll when that frame was taken (the car pitches +-2 deg braking and reversing; with a
    fixed plane the floor 1-2 m ahead then reads as an obstacle)."""

    def __init__(self, keep=2.0, max_gap=0.15, max_dev=8.0):
        self.keep = keep
        self.max_gap = max_gap          # no sample this close to the frame's time -> no IMU tilt
        self.max_dev = max_dev          # tilt this far from the configured one -> don't trust it
        self.t = []
        self.v = []

    def add(self, t, pitch_deg, roll_deg):
        self.t.append(t)
        self.v.append((pitch_deg, roll_deg))
        while self.t and self.t[0] < t - self.keep:
            self.t.pop(0)
            self.v.pop(0)

    def at(self, t, ref=None):
        """(pitch, roll) nearest to time t, or None (no sample within max_gap, or too far from ref)."""
        if not self.t:
            return None
        i = int(np.argmin(np.abs(np.asarray(self.t) - t)))
        if abs(self.t[i] - t) > self.max_gap:
            return None
        p, r = self.v[i]
        if ref is not None and (abs(p - ref[0]) > self.max_dev or abs(r - ref[1]) > self.max_dev):
            return None
        return p, r


def plane_support(pts, n, d, tol=0.025, max_range=3.0):
    """Diagnostic: fraction of points below the camera within 3 m that lie within tol of the plane."""
    sel = pts[(pts[:, 1] > 0.0) & (pts[:, 2] < max_range)]
    if sel.shape[0] == 0:
        return 0.0
    return float(np.count_nonzero(np.abs(sel @ n + d) < tol)) / sel.shape[0]


def ground_axes(n):
    """Forward and left unit vectors lying in the floor plane (for a camera looking along +z)."""
    z = np.array([0.0, 0.0, 1.0])
    f = z - np.dot(z, n) * n
    f /= np.linalg.norm(f)
    left = np.cross(n, f)
    return f, left


def pseudo_scan(pts, n, d, n_bins=110, fov_deg=110.0, hmin0=0.03, hmin_slope=0.01, hmax=0.8,
                percentile=10.0, min_pts=3, range_max=6.0):
    """Obstacle points between the floor-relative heights [hmin(r), hmax] -> one range per bearing.

    Angles follow REP-103 (positive = left). Returns (angle_min, angle_increment, ranges) where
    empty bins are +inf. Uses a low percentile per bin rather than the minimum (the open box
    shell has window cut-outs; its frame still shows up in the 10th percentile).
    """
    h = pts @ n + d
    f, left = ground_axes(n)
    fwd = pts @ f
    lat = pts @ left
    rng_ = np.hypot(fwd, lat)
    hmin = hmin0 + hmin_slope * rng_
    m = (h > hmin) & (h < hmax) & (fwd > 0.05) & (rng_ < range_max)
    ang = np.arctan2(lat[m], fwd[m])
    r = rng_[m]
    half = math.radians(fov_deg) / 2.0
    inc = 2.0 * half / n_bins
    idx = np.floor((ang + half) / inc).astype(int)
    ok = (idx >= 0) & (idx < n_bins)
    idx, r = idx[ok], r[ok]
    ranges = np.full(n_bins, np.inf)
    if idx.size:
        order = np.argsort(idx, kind='stable')
        idx, r = idx[order], r[order]
        bounds = np.searchsorted(idx, np.arange(n_bins + 1))
        for b in range(n_bins):
            seg = r[bounds[b]:bounds[b + 1]]
            if seg.size >= min_pts:
                ranges[b] = np.percentile(seg, percentile)
    return -half, inc, ranges


def missing_depth_fraction(missing, grid_uv, fx, cx, cy, fy, cam_height, near=1.5, n_bins=110,
                           fov_deg=110.0, plane=None, near_min=0.4):
    """Fraction of pixels with no depth, per bearing bin, in the image region where the floor
    is closer than `near` metres. Glossy mats and glare leave holes there: treat as unknown.

    plane = (n, d) of the floor in the optical frame (as depth_scan uses): the region is then the
    pixels whose ray meets the floor between `near_min` and `near`, so a tilted camera is handled,
    and the bottom rows, where the floor is closer than the ZED's min_depth (0.3 m) and never has
    depth, are left out. Without a plane: the old rule (level camera, every row below the 1.5 m
    floor line). On the car (nose up 5.6 deg, 0.13 m) that region also held the rows above the
    horizon and the floor within 0.3 m: ~30% 'missing' on an empty court (1 Dec bags)."""
    vv, uu = grid_uv
    if plane is not None:
        n, d = plane
        rx, ry = (uu - cx) / fx, (vv - cy) / fy          # ray with z = 1: (rx, ry, 1)
        den = n[0] * rx + n[1] * ry + n[2]                # n . ray; < 0 = the ray goes down to the floor
        with np.errstate(divide='ignore', invalid='ignore'):
            t = np.where(den < -1e-6, -d / den, np.inf)   # depth (z) where the ray meets the floor
        region = (t >= near_min) & (t < near)
    else:
        v_near = cy + fy * cam_height / near
        region = vv > v_near
    ang = np.arctan2(-(uu - cx) / fx, 1.0)
    half = math.radians(fov_deg) / 2.0
    inc = 2.0 * half / n_bins
    idx = np.floor((ang + half) / inc).astype(int)
    frac = np.zeros(n_bins)
    for b in range(n_bins):
        sel = region & (idx == b)
        k = np.count_nonzero(sel)
        frac[b] = np.count_nonzero(missing & sel) / float(k) if k else 0.0
    return frac
