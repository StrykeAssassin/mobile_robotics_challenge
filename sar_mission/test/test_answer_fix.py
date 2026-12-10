"""Answer positions: last fixes before the answer file is written (core/answer_fix.py)."""
import pytest

import math

from sar_mission.core.answer_fix import clamp_to_court, drop_duplicates, piece_outline_point, snap_to_piece

CONE = {'type': 'cone', 'x': 5.80, 'y': 5.20, 'sx': 0.48, 'sy': 0.48}                              # piece 10
LONG_BOX = {'type': 'box', 'x': 5.19, 'y': 3.10, 'yaw': math.radians(26), 'sx': 1.24, 'sy': 0.23}  # piece 6


def test_positions_outside_the_court_are_pulled_onto_it():
    # 10 Dec answers: x = -18 cm and 656 cm on a 6.38 m wide court
    assert clamp_to_court(-0.18, 2.35, 9.72, 6.38) == pytest.approx((0.02, 2.35))
    assert clamp_to_court(4.0, 6.56, 9.72, 6.38) == pytest.approx((4.0, 6.36))
    assert clamp_to_court(10.5, -1.0, 9.72, 6.38) == pytest.approx((9.70, 0.02))


def test_positions_on_the_court_are_unchanged():
    assert clamp_to_court(3.21, 4.56, 9.72, 6.38) == (3.21, 4.56)


def test_a_card_near_a_cone_goes_onto_its_side():
    (x, y), i = snap_to_piece(5.80 + 0.70, 5.20, [LONG_BOX, CONE])
    assert i == 1
    assert (x, y) == pytest.approx((5.80 + 0.24, 5.20))


def test_a_card_near_the_long_box_goes_onto_the_face_it_was_seen_on():
    c, s = math.cos(math.radians(26)), math.sin(math.radians(26))
    # 0.5 m out from the middle of one long face, and 0.05 m inside the other
    for off, side in ((0.115 + 0.5, 1), (-(0.115 - 0.05), -1)):
        (x, y), i = snap_to_piece(5.19 - s * off, 3.10 + c * off, [LONG_BOX, CONE])
        assert i == 0
        assert (x, y) == pytest.approx((5.19 - s * 0.115 * side, 3.10 + c * 0.115 * side))


def test_a_card_far_from_every_piece_stays_where_it_is():
    assert snap_to_piece(1.0, 1.0, [LONG_BOX, CONE], max_dist=0.8) == ((1.0, 1.0), None)


def test_outline_distance():
    _, d = piece_outline_point(5.80 + 1.24, 5.20, CONE)
    assert d == pytest.approx(1.0)


def test_one_card_seen_twice_is_one_line_and_the_next_card_moves_up():
    def e(c, x, y):
        return {'class': c, '_ax': x, '_ay': y}
    # two sightings of one THREAT snapped onto the same face of the cone, an INJURED card on that cone
    # too, and a second THREAT card elsewhere
    entries = [e('THREAT', 6.04, 5.20), e('INJURED', 6.03, 5.22), e('THREAT', 6.03, 5.31),
               e('THREAT', 2.0, 1.0)]
    assert drop_duplicates(entries, 0.4) == [entries[0], entries[1], entries[3]]
    assert drop_duplicates(entries, 0.0) == entries


def test_cards_back_to_back_on_the_long_box_go_onto_their_own_faces():
    # 10 Dec: a piece can carry cards on several faces. Drift put both estimates on the same side of the
    # 0.23 m box; the way each card faces decides its face
    c, s = math.cos(math.radians(26)), math.sin(math.radians(26))
    n = (-s, c)                                   # the box's +y face points this way
    near = (5.19 + 0.3 * n[0], 3.10 + 0.3 * n[1])
    (x1, y1), _ = snap_to_piece(*near, [LONG_BOX, CONE], facing=n)
    (x2, y2), _ = snap_to_piece(*near, [LONG_BOX, CONE], facing=(-n[0], -n[1]))
    assert (x1, y1) == pytest.approx((5.19 + 0.115 * n[0], 3.10 + 0.115 * n[1]))
    assert (x2, y2) == pytest.approx((5.19 - 0.115 * n[0], 3.10 - 0.115 * n[1]))


def test_card_on_the_end_of_the_long_box():
    c, s = math.cos(math.radians(26)), math.sin(math.radians(26))
    (x, y), i = snap_to_piece(5.19 + 0.2 * c, 3.10 + 0.2 * s, [LONG_BOX], facing=(c, s))
    assert i == 0 and (x, y) == pytest.approx((5.19 + 0.62 * c, 3.10 + 0.62 * s))


def test_same_class_cards_facing_different_ways_are_both_kept():
    def e(x, y, f):
        return {'class': 'THREAT', '_ax': x, '_ay': y, '_facing': f}
    back_to_back = [e(5.0, 5.0, (0.0, -1.0)), e(5.0, 5.23, (0.0, 1.0))]
    assert drop_duplicates(back_to_back, 0.4) == back_to_back
    seen_twice = [e(5.0, 5.0, (0.0, -1.0)), e(5.1, 5.0, (0.2, -0.98))]
    assert drop_duplicates(seen_twice, 0.4) == seen_twice[:1]
