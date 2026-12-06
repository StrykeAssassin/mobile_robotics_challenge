"""The course file's search route (6 Dec coverage path): loads, and stays drivable and legal."""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from sar_mission.core.course import load_course, piece_outline_points  # noqa: E402

COURSE = os.path.join(os.path.dirname(__file__), '..', 'config', 'course_squash.yaml')


def _route():
    c = load_course(COURSE)
    sr = c['search_route']
    assert sr and sr['start'] == 'SW'
    s = c['starts']['SW']
    return c, [(s.x, s.y)] + sr['points']


def _dense(pts, step=0.05):
    out = []
    for (ax, ay), (bx, by) in zip(pts[:-1], pts[1:]):
        n = max(1, int(math.hypot(bx - ax, by - ay) / step))
        out += [(ax + (bx - ax) * k / n, ay + (by - ay) * k / n) for k in range(n)]
    return np.array(out)


def test_loads_with_a_sensible_length():
    _, pts = _route()
    length = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts[:-1], pts[1:]))
    assert 60.0 < length < 85.0
    assert max(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts[:-1], pts[1:])) < 1.0


def test_clear_of_pieces_and_walls():
    c, pts = _route()
    q = _dense(pts)
    P = np.array(piece_outline_points(c, 0.02))
    d = np.sqrt(((q[:, None, :] - P[None, :, :]) ** 2).sum(axis=2)).min(axis=1)
    w, h = c['arena_size']
    assert d.min() > 0.30
    far = np.hypot(q[:, 0] - pts[0][0], q[:, 1] - pts[0][1]) > 1.0
    assert np.minimum.reduce([q[far, 0], w - q[far, 0], q[far, 1], h - q[far, 1]]).min() > 0.45


def test_never_inside_the_other_zones():
    c, pts = _route()
    q = _dense(pts)
    w, h = c['arena_size']
    for x0, y0, x1, y1 in ((w - 1.5, 0, w, 1.5), (w - 1.5, h - 1.5, w, h), (0, h - 1.5, 1.5, h)):
        assert not np.any((q[:, 0] > x0) & (q[:, 0] < x1) & (q[:, 1] > y0) & (q[:, 1] < y1))
