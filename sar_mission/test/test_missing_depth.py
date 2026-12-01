"""Hole check in depth_scan (unknown_fraction): an empty court must not read as 'blocked'.

1 Dec bags: with the car's camera (320x180, fx 134.7, 0.13 m up, nose up 5.6 deg) 40-50 of 110 beams
were flagged on an EMPTY court and the car would not move. The old rule counted depth beyond 6 m as
missing, looked at rows above the horizon (it assumed a level camera) and at the floor closer than
the ZED min_depth (0.3 m), which never has depth.
"""
import numpy as np

from sar_mission.core.floor import (depth_to_points, fixed_floor_plane, ground_axes,
                                    missing_depth_fraction)

W, H, FX, CX, CY = 320, 180, 134.7, 156.6, 88.2      # the car's depth camera_info (1 Dec bags)
CAM_H, PITCH, ROLL = 0.13, -5.6, -0.4                 # config/car.yaml


def court_depth(far_wall=9.0, box=None, min_depth=0.3):
    """ZED-style depth image: floor, a wall `far_wall` m ahead, -inf closer than min_depth.
    box = (forward distance, half width): a black box that gives NO depth (NaN), 0.5 m tall."""
    n, d = fixed_floor_plane(CAM_H, PITCH, ROLL)
    f, left = ground_axes(n)
    v, u = np.mgrid[0:H, 0:W].astype(float)
    ray = np.stack([(u - CX) / FX, (v - CY) / FX, np.ones_like(u)], axis=-1)
    with np.errstate(divide='ignore', invalid='ignore'):
        den = ray @ n
        t_floor = np.where(den < 0, -d / den, np.inf)
        fr = ray @ f
        t_wall = np.where(fr > 0, far_wall / fr, np.inf)
    depth = np.minimum(t_floor, t_wall)
    if box is not None:
        dist, half = box
        with np.errstate(divide='ignore', invalid='ignore'):
            t_box = np.where(fr > 0, dist / fr, np.inf)
        p = ray * t_box[..., None]
        hit = (np.abs(p @ left) < half) & ((p @ n + d) < 0.5) & (t_box < depth)
        depth = np.where(hit, np.nan, depth)
    depth = np.where(depth < min_depth, -np.inf, depth)      # ZED: -inf = closer than min_depth
    return depth.astype(np.float32), (n, d)


def holes(depth, plane):
    _, _, missing, grid_uv = depth_to_points(depth, FX, FX, CX, CY, step=4, max_range=6.0)
    return missing_depth_fraction(missing, grid_uv, FX, CX, CY, FX, CAM_H, plane=plane)


def bins_with_data():
    ang = np.degrees(np.arctan2(-(np.arange(0, W, 4) - CX) / FX, 1.0))
    return np.unique(np.floor(ang + 55.0).astype(int))


def test_empty_court_old_rule_flagged_many_beams():
    depth, _ = court_depth()
    d = depth[::4, ::4]
    old_missing = ~(np.isfinite(d) & (d > 0.05) & (d < 6.0))      # the old definition
    vv, uu = np.mgrid[0:H:4, 0:W:4]
    old = missing_depth_fraction(old_missing, (vv, uu), FX, CX, CY, FX, CAM_H)
    assert np.all(old[bins_with_data()] > 0.25)       # ~1/3 'missing' with nothing there: the 1 Dec bug


def test_empty_court_new_rule_is_clear():
    depth, plane = court_depth()
    assert np.max(holes(depth, plane)) < 0.05


def test_far_depth_is_not_missing():
    depth = np.array([[np.nan, 0.0, -np.inf, np.inf, 8.0, 2.0]], dtype=np.float32)
    pts, _, missing, _ = depth_to_points(depth, 1.0, 1.0, 0.0, 0.0, step=1, max_range=6.0)
    assert missing.tolist() == [[True, True, True, True, False, False]]
    assert pts.shape[0] == 1                           # only the 2 m pixel becomes a point


def test_no_depth_box_ahead_is_still_flagged():
    depth, plane = court_depth(box=(0.6, 0.2))
    h = holes(depth, plane)
    b = bins_with_data()                               # 80 pixel columns -> some 1-deg bins are empty
    centre = h[b[(b >= 52) & (b < 58)]]                # bearings -3..+3 deg
    side = h[b[(b < 30) | (b >= 80)]]                  # beyond +-25 deg
    assert centre.size >= 3 and np.all(centre > 0.4)
    assert np.max(side) < 0.05


def test_far_wall_any_distance_is_clear():
    for wall in (2.0, 4.0, 7.0, 12.0):
        depth, plane = court_depth(far_wall=wall)
        assert np.max(holes(depth, plane)) < 0.05, wall


def test_level_camera_rows_alone_are_not_enough():
    """Without the plane (old row rule) the floor closer than min_depth (-inf) still counts."""
    depth, plane = court_depth()
    _, _, missing, grid_uv = depth_to_points(depth, FX, FX, CX, CY, step=4, max_range=6.0)
    old_rows = missing_depth_fraction(missing, grid_uv, FX, CX, CY, FX, CAM_H)
    assert np.min(old_rows[bins_with_data()]) > 0.15        # 4 of 20 sampled rows: floor < 0.3 m
    assert np.max(holes(depth, plane)) < 0.05
