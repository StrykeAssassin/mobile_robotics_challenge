"""Known-map routes on the squash court: the search loop and route legs stay clear of the pieces."""
import os

from sar_mission.core import layout as L
from sar_mission.core import waypoints as W
from sar_mission.core.course import course_prior, load_course
from sar_mission.core.geometry import start_pose_from_corner
from sar_mission.core.known_route import _leg_min, clean_route

HERE = os.path.dirname(os.path.abspath(__file__))
COURSE = os.path.join(HERE, '..', 'config', 'course_squash.yaml')


def _setup(corner):
    c = load_course(COURSE)
    lay = L.generate_challenge(seed=0, arena=tuple(c['arena_size']), n_boards=12, start_corner=corner,
                               obstacles=c['obstacles'])
    start = start_pose_from_corner(corner, lay['arena'], 0.75, 'edge')
    return c, course_prior(c), L.arena_frame(lay, start), start


def test_search_loop_is_clear_from_every_corner():
    for corner in ('SW', 'SE', 'NE', 'NW'):
        c, pm, arena, start = _setup(corner)
        loop = c['search_loop']
        assert loop is not None
        ar = W.ArenaRoutes(arena, start, pattern=['ring'], corner_cut=loop['corner_radius'], bounds=loop['bounds'])
        dims = (arena.size_x, arena.size_y)
        route = clean_route(pm, ar.first, 0.25, dims)
        lap = clean_route(pm, ar.ring(route[-1], 0.0), 0.25, dims)
        for r in (route[1:], lap):           # route[0] is the lead point out of the start zone
            worst = min(_leg_min(pm, p, q)[0] for p, q in zip(r[:-1], r[1:]))
            assert worst >= 0.2, '%s: a leg passes %.2f m from a piece' % (corner, worst)


def test_legs_are_checked_not_just_points():
    c, pm, arena, start = _setup('SW')
    ar = W.ArenaRoutes(arena, start, pattern=['ring'], inset=1.3, corner_cut=1.9)
    dims = (arena.size_x, arena.size_y)
    old = clean_route(pm, ar.first, 0.6, dims, segments=False)
    new = clean_route(pm, ar.first, 0.6, dims)
    assert min(_leg_min(pm, p, q)[0] for p, q in zip(old[:-1], old[1:])) < 0.1     # the 3 Dec finding
    # 8 Dec: cones measured with a 0.34 m square base (drawn 0.48 m across): one leg of this fallback ring
    # passes cone 2 at 0.20 m; the mission drives the course file's routes (test_search_route checks those)
    assert min(_leg_min(pm, p, q)[0] for p, q in zip(new[:-1], new[1:])) > 0.15
