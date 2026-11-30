"""floor_mode fixed: plane from camera height + IMU pitch/roll (sign conventions of tools/imu_tilt.py)."""
import math

import numpy as np

from sar_mission.core.floor import fixed_floor_plane, plane_support, pseudo_scan


def tilt_from_accel(ax, ay, az):        # same formula as tools/imu_tilt.py
    g = math.sqrt(ax * ax + ay * ay + az * az)
    return -math.degrees(math.asin(ax / g)), math.degrees(math.atan2(ay, az))


def test_level():
    n, d = fixed_floor_plane(0.13, 0.0, 0.0)
    assert np.allclose(n, [0, -1, 0]) and d == 0.13


def test_matches_gravity_and_floor_pitch_deg():
    a = np.array([0.85, 0.11, 9.68])            # 26 Nov reading: nose up 5 deg
    pitch, roll = tilt_from_accel(*a)
    assert pitch < -4.9 and roll > 0
    n, _ = fixed_floor_plane(0.13, pitch, roll)
    u = a / np.linalg.norm(a)                   # world up in the IMU frame (x fwd, y left, z up)
    assert np.allclose(n, [-u[1], -u[2], u[0]], atol=1e-3)      # same vector in the optical frame
    assert abs(math.degrees(math.asin(-n[2])) - pitch) < 1e-6   # what /sar/floor reports as pitch_deg


def _floor_and_box(pitch_deg, box=True):
    """Points of a floor (and a 0.3 m box 1 m ahead) seen by a camera 0.13 m up, pitched by pitch_deg."""
    xs, zs = np.meshgrid(np.linspace(-2, 2, 81), np.linspace(0.3, 5, 95))
    world = [np.stack([zs.ravel(), -xs.ravel(), np.zeros(xs.size)], 1)]     # x fwd, y left, z up
    if box:
        yy, hh = np.meshgrid(np.linspace(-0.15, 0.15, 13), np.linspace(0.0, 0.3, 13))
        world.append(np.stack([np.full(yy.size, 1.0), yy.ravel(), hh.ravel()], 1))
    p = np.vstack(world) - [0, 0, 0.13]
    b = math.radians(pitch_deg)                 # REP-103 pitch: rotate world into the camera body
    ry = np.array([[math.cos(b), 0, math.sin(b)], [0, 1, 0], [-math.sin(b), 0, math.cos(b)]])
    body = p @ ry                               # = Ry^T p for each row
    return np.stack([-body[:, 1], -body[:, 2], body[:, 0]], 1)       # body -> optical


def test_tilted_camera_clean_floor_and_box():
    pts = _floor_and_box(-6.0)                  # nose up 6 deg
    n, d = fixed_floor_plane(0.13, -6.0, 0.0)
    _, _, r = pseudo_scan(pts, n, d)
    ahead = r[50:60]
    assert np.isfinite(ahead).any() and abs(np.nanmin(ahead) - 1.0) < 0.05
    _, _, r_empty = pseudo_scan(_floor_and_box(-6.0, box=False), n, d)
    assert not np.isfinite(r_empty).any()
    assert plane_support(pts, n, d) > plane_support(pts, *fixed_floor_plane(0.13, 6.0, 0.0))
