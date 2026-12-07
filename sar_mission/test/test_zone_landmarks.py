"""Corner-zone tape squares as localizer landmarks (core/zone_landmarks.py, MapLocalizer.correct_zones)."""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from sar_mission.core.course import course_prior, load_course  # noqa: E402
from sar_mission.core.geometry import ArenaFrame, Pose2D  # noqa: E402
from sar_mission.core.localizer import MapLocalizer, compose, relative  # noqa: E402
from sar_mission.core.zone_landmarks import ZoneOutlines  # noqa: E402

COURSE = os.path.join(os.path.dirname(__file__), '..', 'config', 'course_squash.yaml')
EXITS = {'yellow': (0.75, 0.75), 'blue': (8.97, 0.75), 'green': (8.97, 5.63), 'red': (0.75, 5.63)}


def outline_points(cx, cy, half=0.75, step=0.02):
    t = np.arange(-half, half, step)
    one = np.full_like(t, half)
    xs = np.concatenate([t, one, -t, -one]) + cx
    ys = np.concatenate([-one, t, one, -t]) + cy
    return np.stack([xs, ys], 1)


def camera_view(true_pose, world_pts, fov_deg=110, rmin=0.5, rmax=3.5, noise=0.02, rng=None, max_pts=200):
    """Floor points the camera at true_pose would see, in the car frame (camera 0.2 m ahead)."""
    rng = rng or np.random.RandomState(0)
    c, s = math.cos(true_pose.yaw), math.sin(true_pose.yaw)
    dx, dy = world_pts[:, 0] - true_pose.x, world_pts[:, 1] - true_pose.y
    px, py = c * dx + s * dy, -s * dx + c * dy
    cx = px - 0.2
    r = np.hypot(cx, py)
    a = np.degrees(np.arctan2(py, cx))
    keep = (r > rmin) & (r < rmax) & (np.abs(a) < fov_deg / 2)
    pts = np.stack([px[keep], py[keep]], 1) + rng.normal(0, noise, (int(keep.sum()), 2))
    if len(pts) > max_pts:
        pts = pts[rng.choice(len(pts), max_pts, replace=False)]
    return pts


def setup(true_start, off=(0.3, -0.2, 5.0)):
    course = load_course(COURSE)
    pm = course_prior(course, res=0.05)
    believed = Pose2D(true_start.x + off[0], true_start.y + off[1], true_start.yaw + math.radians(off[2]))
    loc = MapLocalizer(pm, ArenaFrame(believed, arena_size=[9.72, 6.38]), rng=np.random.RandomState(1))
    raw0 = Pose2D(0.0, 0.0, 0.0)            # odom frame = where the car believes it started
    loc.predict(raw0, 0.0)
    return loc, raw0


def err(loc, raw, truth):
    est = loc.raw_to_arena(loc.corrected(raw)) if False else loc.estimate()
    return math.hypot(est.x - truth.x, est.y - truth.y)


def drive_towards_yellow(use_zones, colours=('yellow',), extra=None):
    """Car believed 0.36 m / 5 deg off, driving west towards the yellow square, 15 cm a step."""
    truth = Pose2D(4.0, 1.3, math.pi)
    loc, raw = setup(truth)
    outlines = ZoneOutlines.from_exits(EXITS, colours=set(colours))
    tape = outline_points(*EXITS['yellow'])
    rng = np.random.RandomState(2)
    used_any = 0
    for k in range(12):
        step = Pose2D(0.15, 0.0, 0.0)
        truth = compose(truth, step)
        raw = compose(raw, step)
        loc.predict(raw, 0.2 * (k + 1))
        obs = {'yellow': camera_view(truth, tape, rng=rng)}
        if extra is not None:
            obs.update(extra(truth, rng))
        if use_zones:
            used_any += bool(loc.correct_zones(raw, obs, outlines))
    est = loc.estimate()
    return math.hypot(est.x - truth.x, est.y - truth.y), used_any, loc, raw, truth


def test_outline_distance():
    z = ZoneOutlines({'yellow': (0.75, 0.75, 0.75, 0.75)})
    assert abs(z.dist('yellow', 0.75, 0.75) - 0.75) < 1e-9      # centre: 0.75 from every side
    assert abs(z.dist('yellow', 1.5, 0.75)) < 1e-9              # on the east side
    assert abs(z.dist('yellow', 2.0, 0.75) - 0.5) < 1e-9        # 0.5 m east of it
    assert abs(z.dist('yellow', 2.0, 2.0) - math.hypot(0.5, 0.5)) < 1e-9


def test_tape_in_view_pulls_the_pose_to_the_truth():
    e_without, _, _, _, _ = drive_towards_yellow(False)
    e_with, used, _, _, _ = drive_towards_yellow(True)
    assert e_without > 0.3                 # nothing corrects it without the zones
    assert used >= 4
    assert e_with < 0.12


def test_correction_reaches_the_published_pose():
    _, _, loc, raw, truth = drive_towards_yellow(True)
    pose = loc.corrected(raw)              # odom frame of the believed start
    a = loc.arena
    x, y = a.to_arena(pose.x, pose.y)
    # rate-limited (4 cm an update), so not all the way after 12 updates, but well on its way
    assert math.hypot(x - truth.x, y - truth.y) < 0.25


def test_floor_colour_noise_is_not_used():
    # yellow-ish wood floor everywhere in view instead of the tape: no update at all
    truth = Pose2D(4.0, 1.3, math.pi)
    loc, raw = setup(truth)
    outlines = ZoneOutlines.from_exits(EXITS, colours={'yellow'})
    rng = np.random.RandomState(3)
    floor = np.stack([rng.uniform(0, 9.72, 4000), rng.uniform(0, 6.38, 4000)], 1)
    assert loc.correct_zones(raw, {'yellow': camera_view(truth, floor, rng=rng)}, outlines) == {}


def test_far_from_any_zone_nothing_is_used():
    truth = Pose2D(5.0, 3.2, 0.0)          # middle of the court, facing east
    loc, raw = setup(truth, off=(0, 0, 0))
    outlines = ZoneOutlines.from_exits(EXITS, colours={'yellow', 'blue', 'green'})
    line = np.stack([np.full(300, 6.5), np.linspace(2.0, 4.5, 300)], 1)   # a court line, any colour
    obs = dict((c, camera_view(truth, line)) for c in ('yellow', 'blue', 'green'))
    assert loc.correct_zones(raw, obs, outlines) == {}


def test_red_is_left_out_by_default_colours():
    z = ZoneOutlines.from_exits(EXITS, colours={'yellow', 'blue', 'green'})
    assert 'red' not in z and 'yellow' in z
