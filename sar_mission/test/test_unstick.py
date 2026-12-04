"""Mapper's last-resort back-out (4 Dec: the car sat wedged in a corner for 40 s)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from sar_mission.core.exploration import MapperLogic, MapperParams  # noqa: E402
from sar_mission.core.geometry import Pose2D  # noqa: E402


class _P(object):
    reverse_allowed = True


class _Driver(object):
    def __init__(self, rear=1.0):
        self.p, self.rear = _P(), rear

    def rear_free(self, pose, u, horizon=1.0):
        return min(self.rear, horizon)


def _mapper(rear=1.0):
    m = MapperLogic.__new__(MapperLogic)
    m.p = MapperParams()
    m.driver = _Driver(rear)
    m.phase, m.route, m.idx = 'ring', [(1, 1), (2, 2), (3, 3)], 0
    m.anchor = m.unstick_until = m.unstick_from = None
    m.unstick_n, m.visited, m.events = 0, [], []
    m.pause_until = None
    m.log = lambda now, msg: m.events.append(msg)
    return m


def test_backs_out_straight_then_skips():
    m, pose = _mapper(), Pose2D(0, 0, 0)
    assert m._unstick(0.0, pose) is None
    assert m._unstick(9.0, pose) is None              # not yet
    u, speed, status = m._unstick(10.5, pose)
    assert (u, speed) == (0.0, -1) and 'backing_out' in status
    assert m._unstick(11.0, pose)[1] == -1            # still reversing
    assert m._unstick(11.6, pose)[1] == -1            # didn't move: second try
    out = m._unstick(12.7, pose)                      # still didn't move: give up, skip the point
    assert out[1] == 0 and m.idx == 1 and m.unstick_n == 0


def test_progress_resets_the_clock():
    m = _mapper()
    m._unstick(0.0, Pose2D(0, 0, 0))
    assert m._unstick(8.0, Pose2D(0.5, 0, 0)) is None
    assert m._unstick(15.0, Pose2D(0.5, 0, 0)) is None   # only 7 s since it last moved


def test_wall_behind_skips_without_reversing():
    m, pose = _mapper(rear=0.1), Pose2D(0, 0, 0)
    m._unstick(0.0, pose)
    out = m._unstick(10.5, pose)
    assert out[1] == 0 and m.idx == 1
