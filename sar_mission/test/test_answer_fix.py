"""Answer positions: last fixes before the answer file is written (core/answer_fix.py)."""
import pytest

from sar_mission.core.answer_fix import clamp_to_court


def test_positions_outside_the_court_are_pulled_onto_it():
    # 10 Dec answers: x = -18 cm and 656 cm on a 6.38 m wide court
    assert clamp_to_court(-0.18, 2.35, 9.72, 6.38) == pytest.approx((0.02, 2.35))
    assert clamp_to_court(4.0, 6.56, 9.72, 6.38) == pytest.approx((4.0, 6.36))
    assert clamp_to_court(10.5, -1.0, 9.72, 6.38) == pytest.approx((9.70, 0.02))


def test_positions_on_the_court_are_unchanged():
    assert clamp_to_court(3.21, 4.56, 9.72, 6.38) == (3.21, 4.56)
