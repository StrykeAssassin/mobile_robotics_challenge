"""11 Dec: exit_colour:= wins over the stars; end_at:= fits the timers to the time left."""
import math

from sar_mission.core import waypoints as W
from sar_mission.core.geometry import ArenaFrame, Pose2D, start_pose_from_corner
from sar_mission.core.mission import MissionLogic, MissionParams


def make(**kw):
    start = start_pose_from_corner('SW', arena_size=(9.72, 6.38))
    arena = ArenaFrame(start, arena_size=(9.72, 6.38), zone=(1.065, 0.755))
    p = MissionParams(start_on='immediate', jump_threshold=100.0, **kw)
    gates = W.default_gates(arena, colours=('yellow', 'blue', 'green', 'red'))
    m = MissionLogic(p, arena, W.lanes(arena, start), lambda xy, hd: W.ring(arena, xy, hd), gates)
    return m, arena


def test_stars_decide_without_exit_force():
    m, arena = make()
    m._choose_gate(0.0, Pose2D(0.0, 0.0, 0.0), {'allowed': ['green']}, {})
    assert m.exit_colour == 'green'


def test_exit_force_beats_the_stars():
    m, arena = make(exit_force='blue')
    m._choose_gate(0.0, Pose2D(0.0, 0.0, 0.0), {'allowed': ['green']}, {})
    assert m.exit_colour == 'blue'
    assert m.exit_target is not None


def test_exit_force_without_any_star():
    m, arena = make(exit_force='red')
    m._choose_gate(0.0, Pose2D(0.0, 0.0, 0.0), {}, {})
    assert m.exit_colour == 'red'


def test_retime():
    m, _ = make(lanes_end=450.0, ring_end=450.0, forced_exit=500.0, estop=590.0)
    r, f, e = m.retime(420.0)
    assert (r, f, e) == (300.0, 330.0, 420.0) and m.p.lanes_end == 300.0
    r, f, e = m.retime(100.0)                  # very little time: leave almost at once
    assert e == 100.0 and f == 10.0 and r == 5.0


def test_exit_force_start_zone():
    m, arena = make(exit_force='start')
    m._choose_gate(0.0, Pose2D(3.0, 1.0, 0.0), {'allowed': ['green']}, {})
    sx, sy = arena.to_odom(*m.start_xy_arena)
    assert math.hypot(m._gate_raw[0] - sx, m._gate_raw[1] - sy) < 1e-6
