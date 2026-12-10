import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'tools'))
import answer_redo as AR  # noqa: E402


def test_ray_hits_the_near_face_of_a_box():
    box = {'type': 'box', 'x': 3.0, 'y': 1.0, 'yaw': 0.0, 'sx': 1.0, 'sy': 0.5}
    segs = [((0, j), sg) for j, sg in enumerate(AR.piece_faces(box))]
    d, key, pt = AR.ray_hit(0.0, 1.0, 0.0, segs)
    assert abs(d - 2.5) < 1e-6 and abs(pt[0] - 2.5) < 1e-6 and abs(pt[1] - 1.0) < 1e-6


def test_ray_misses_and_wall_first():
    box = {'type': 'box', 'x': 3.0, 'y': 1.0, 'yaw': 0.0, 'sx': 1.0, 'sy': 0.5}
    segs = [((0, j), sg) for j, sg in enumerate(AR.piece_faces(box))]
    assert AR.ray_hit(0.0, 1.0, math.pi, segs) is None
    segs.append((('wall', 0), ((2.0, -5.0), (2.0, 5.0))))
    assert AR.ray_hit(0.0, 1.0, 0.0, segs)[1] == ('wall', 0)


def test_judges_frame_round_trip():
    size = (9.72, 6.38)
    jx, jy = AR.judges(4.22, 0.2, size)
    assert (round(jx), round(jy)) == (618, 422)
    ax, ay = AR.arena_xy(jx, jy, size)
    assert abs(ax - 4.22) < 1e-9 and abs(ay - 0.2) < 1e-9


def test_hybrid_moves_only_onto_same_class_within_1m_and_keeps_every_line():
    car = [('THREAT', 100.0, 100.0), ('SAFE', 300.0, 300.0), ('SAFE', 500.0, 500.0)]
    rays = [{'cls': 'THREAT', 'xy': (150.0, 120.0)},       # 54 cm: moves
            {'cls': 'THREAT', 'xy': (310.0, 300.0)},       # wrong class for the SAFE line
            {'cls': 'SAFE', 'xy': (650.0, 500.0)}]         # 150 cm: too far
    out = AR.hybrid(car, rays)
    assert out == [('THREAT', 150.0, 120.0), ('SAFE', 300.0, 300.0), ('SAFE', 500.0, 500.0)]


def test_check_and_clamp():
    size = (9.72, 6.38)
    rows = [('THREAT', -8.0, 744.0), ('BOGUS', 10.0, 10.0)]
    assert len(AR.check(rows, size)) == 2
    fixed = AR.clamp_rows(rows[:1], size)
    assert fixed[0][1] == 2.0 and not AR.check(fixed, size)
