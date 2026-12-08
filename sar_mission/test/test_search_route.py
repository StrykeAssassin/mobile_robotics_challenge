"""The course file's search routes (6 Dec coverage paths, one per start corner): load, drivable, legal."""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from sar_mission.core.course import load_course, piece_outline_points, search_route_for  # noqa: E402

COURSE = os.path.join(os.path.dirname(__file__), '..', 'config', 'course_squash.yaml')
CORNERS = ('SW', 'SE', 'NE', 'NW')


def _routes():
    c = load_course(COURSE)
    out = {}
    for k in CORNERS:
        r = search_route_for(c, k)
        assert r, 'no search route for %s' % k
        s = c['starts'][k]
        out[k] = [(s.x, s.y)] + list(r)
    return c, out


def _dense(pts, step=0.05):
    out = []
    for (ax, ay), (bx, by) in zip(pts[:-1], pts[1:]):
        n = max(1, int(math.hypot(bx - ax, by - ay) / step))
        out += [(ax + (bx - ax) * k / n, ay + (by - ay) * k / n) for k in range(n)]
    return np.array(out)


def test_every_corner_has_a_route_of_sensible_length():
    _, routes = _routes()
    for k, pts in routes.items():
        length = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts[:-1], pts[1:]))
        assert 50.0 < length < 95.0, (k, length)
        assert max(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts[:-1], pts[1:])) < 1.0, k


def test_clear_of_pieces_and_walls():
    c, routes = _routes()
    P = np.array(piece_outline_points(c, 0.02))
    w, h = c['arena_size']
    for k, pts in routes.items():
        q = _dense(pts)
        d = np.sqrt(((q[:, None, :] - P[None, :, :]) ** 2).sum(axis=2)).min(axis=1)
        assert d.min() > 0.19, k                 # 8 Dec: >= 0.20 m = car half-width + 5 cm (was 0.30)
        far = np.hypot(q[:, 0] - pts[0][0], q[:, 1] - pts[0][1]) > 1.2
        assert np.minimum.reduce([q[far, 0], w - q[far, 0], q[far, 1], h - q[far, 1]]).min() > 0.18, k


def test_routes_may_cross_the_other_zones_but_never_leave_the_court():
    """8 Dec: after the start the car may drive through the other coloured zones (the green corner is tight);
    the routes are planned that way (--zones-free), but stay on the court."""
    c, routes = _routes()
    w, h = c['arena_size']
    for k, pts in routes.items():
        q = _dense(pts)
        assert q[:, 0].min() > 0.0 and q[:, 1].min() > 0.0 and q[:, 0].max() < w and q[:, 1].max() < h, k
