"""10 Dec (rules): the run ends only with the whole car, all 4 wheels, inside the exit zone."""
import math

from sar_mission.core import waypoints as W
from sar_mission.core.geometry import ArenaFrame, Pose2D, start_pose_from_corner
from sar_mission.core.mission import MissionLogic, MissionParams

# squash court, measured zones; the real car: pose = camera, 0.05 m behind the front bumper, 0.45 m
# ahead of the rear one, 0.30 m wide
REAL = dict(exit_footprint=True, car_front=0.05, car_rear=0.45, car_half_width=0.15, exit_margin=0.05)


def make(**kw):
    start = start_pose_from_corner('SW', arena_size=(9.72, 6.38))
    arena = ArenaFrame(start, arena_size=(9.72, 6.38), zone=(1.065, 0.755))
    p = MissionParams(start_on='immediate', jump_threshold=100.0, gate_tolerance=0.3, gate_half_size=0.45,
                      gate_stop_dist=1.0, **kw)
    m = MissionLogic(p, arena, W.lanes(arena, start), lambda xy, hd: W.ring(arena, xy, hd),
                     W.default_gates(arena))
    return m, arena


def at(arena, ax, ay, heading_deg):
    x, y = arena.to_odom(ax, ay)
    return Pose2D(x, y, arena.yaw_to_odom(math.radians(heading_deg)))


def blue_zone_entry(m, arena):
    """Exiting into the SE (blue) zone, driving east along the south wall."""
    m.exit_target = arena.to_odom(9.72 - 0.5325, 0.3775)
    m._exit_run = (1.0, 0.0, 2.2)
    return m


def test_camera_near_the_zone_centre_is_not_enough():
    # camera 0.25 m short of the zone centre, driving in: the rear bumper is 0.17 m outside the zone
    m, arena = make(**REAL)
    blue_zone_entry(m, arena)
    pose = at(arena, 9.72 - 0.5325 - 0.25, 0.3775, 0)
    assert m.car_overhang(pose, m._zone_rect(*m.exit_target)) > 0.1
    assert not m._at_gate(pose)
    old, _ = make()                                   # the old rule: within 0.3 m of the centre = exited
    blue_zone_entry(old, arena)
    assert old._at_gate(pose)


def test_whole_car_inside_is_exited():
    m, arena = make(**REAL)
    blue_zone_entry(m, arena)
    # the middle of the car (0.2 m behind the camera) on the zone's centre
    assert m._at_gate(at(arena, 9.72 - 0.5325 + 0.2, 0.3775, 0))


def test_the_gate_point_is_moved_in_by_the_camera_offset():
    m, arena = make(**REAL)
    blue_zone_entry(m, arena)
    gx, gy = m._deepen(*arena.to_odom(9.72 - 0.5325, 0.3775))
    assert arena.to_arena(gx, gy) == pytest_approx((9.72 - 0.5325 + 0.2, 0.3775))


def test_crooked_in_the_zone_is_not_exited():
    # centred but turned 60 deg: the corners stick out of the 0.755 m deep zone
    m, arena = make(**REAL)
    blue_zone_entry(m, arena)
    assert not m._at_gate(at(arena, 9.72 - 0.5325 + 0.1, 0.3775, 60))


def pytest_approx(v):
    import pytest
    return pytest.approx(v, abs=1e-6)
