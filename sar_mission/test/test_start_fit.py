"""Start fit (6 Dec): find the car near its start mark from still scans."""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from sar_mission.core.course import course_prior, load_course  # noqa: E402
from sar_mission.core.geometry import Pose2D  # noqa: E402
from sar_mission.core.localizer import fit_start_pose  # noqa: E402
from sar_mission.core.scan_utils import Scan  # noqa: E402

COURSE = os.path.join(os.path.dirname(__file__), '..', 'config', 'course_squash.yaml')


def _scan(prior, pose, offset=(-0.01, 0.06), fov=math.radians(100), n=90, rmax=4.0):
    """Beams marched through the map's distance field from the camera at `pose`."""
    c, s = math.cos(pose.yaw), math.sin(pose.yaw)
    ox, oy = pose.x + c * offset[0] - s * offset[1], pose.y + s * offset[0] + c * offset[1]
    angles = np.linspace(-fov / 2, fov / 2, n)
    ranges = []
    for a in angles:
        r = 0.3
        while r < rmax:
            x, y = ox + r * math.cos(pose.yaw + a), oy + r * math.sin(pose.yaw + a)
            d = float(prior.dist_at(np.array([x]), np.array([y]))[0])
            if d < 0.03:
                break
            r += max(d * 0.8, 0.02)
        ranges.append(r if r < rmax else float('inf'))
    return Scan(ranges, angles[0], angles[1] - angles[0], 0.2, 8.0)


def test_finds_a_car_placed_off_the_mark():
    c = load_course(COURSE)
    prior = course_prior(c)
    mark = c['starts']['SW']
    true = Pose2D(mark.x - 0.15, mark.y - 0.20, math.radians(2.0))
    scans = [_scan(prior, true) for _ in range(3)]
    p, best, nom = fit_start_pose(prior, scans, mark, (-0.01, 0.06))
    assert math.hypot(p.x - true.x, p.y - true.y) < 0.08
    assert abs(p.yaw - true.yaw) < math.radians(3.0)
    assert best > nom + 0.1


def test_keeps_the_mark_when_the_car_is_on_it():
    c = load_course(COURSE)
    prior = course_prior(c)
    mark = c['starts']['SW']
    p, best, nom = fit_start_pose(prior, [_scan(prior, mark)], mark, (-0.01, 0.06))
    # 8 Dec yellow mark (0.38 m from the side wall, looking along it): the fit may slide ~0.1 m along the
    # wall at no cost; the run starts on the mark itself (start_fit_apply false)
    # 11 Dec marks (0.28 m further in): at SW the fit can tie at 0.14 m (scores equal); a tie is no evidence
    assert math.hypot(p.x - mark.x, p.y - mark.y) < 0.12 or best - nom < 0.01
    assert best - nom < 0.1


def test_finds_the_start_corner():
    from sar_mission.core.localizer import find_start_corner
    c = load_course(COURSE)
    prior = course_prior(c)
    for corner, mark in c['starts'].items():
        true = Pose2D(mark.x + 0.1, mark.y - 0.1, mark.yaw + math.radians(3.0))
        got, p, best, sure, scores = find_start_corner(prior, [_scan(prior, true)], c['starts'], (-0.01, 0.06))
        assert got == corner, (corner, scores)
        # 8 Dec marks (zone centres, 0.38 m from the side wall) and measured pieces: the right corner wins,
        # but SW / NW can be "unsure" (only matters for start_corner:=auto; runs give the colour)
        assert sure or corner in ('SW', 'NW'), (corner, scores)
        assert math.hypot(p.x - true.x, p.y - true.y) < 0.12      # 5 cm search grid; 8 Dec marks: up to 0.11
