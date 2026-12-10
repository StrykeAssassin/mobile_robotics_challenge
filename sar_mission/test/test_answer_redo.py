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
