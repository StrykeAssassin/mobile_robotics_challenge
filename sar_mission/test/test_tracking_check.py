"""Odometry guard: a ZED jump (a turn the gyro didn't see, a height jump) is caught and taken out."""
import math

import numpy as np

from sar_mission.core.geometry import ArenaFrame, Pose2D, start_pose_from_corner
from sar_mission.core.grid import LiveGrid
from sar_mission.core.scan_utils import Scan
from sar_mission.core.tracking_check import OdomGuard, TrackingCheck


def drive(jump_at=None, jump_yaw=math.radians(12.5), jump_z=0.0, turn_rate=0.0, secs=10.0):
    """Car driving at 0.4 m/s (optionally turning); the ZED pose jumps at jump_at.
    Returns (guard, true poses, raw poses, guarded poses)."""
    g = OdomGuard(Pose2D, TrackingCheck())
    true, raw, out = [], [], []
    x = y = yaw = 0.0
    off_yaw = 0.0
    z = 0.0
    dt_odom, dt_imu = 1 / 15.0, 1 / 180.0
    t, next_odom = 0.0, 0.0
    while t < secs:
        g.add_gyro(t, turn_rate)
        t += dt_imu
        yaw += turn_rate * dt_imu
        x += 0.4 * math.cos(yaw) * dt_imu
        y += 0.4 * math.sin(yaw) * dt_imu
        if t >= next_odom:
            next_odom += dt_odom
            if jump_at is not None and t >= jump_at and off_yaw == 0.0:
                off_yaw, z = (jump_yaw or 1e-12), jump_z
            r = Pose2D(x, y, yaw + off_yaw)
            true.append(Pose2D(x, y, yaw))
            raw.append(r)
            out.append(g.update(t, r, z))
    return g, true, raw, out


def wrapd(a):
    return abs(math.degrees(math.atan2(math.sin(a), math.cos(a))))


def test_no_false_alarm_when_driving_and_turning():
    for rate in (0.0, 0.3, -0.5):
        g, true, raw, out = drive(turn_rate=rate)
        assert g.n_jumps == 0
        assert abs(out[-1].x - raw[-1].x) < 1e-9


def test_heading_jump_is_caught_and_removed():
    g, true, raw, out = drive(jump_at=4.0)
    assert g.n_jumps == 1
    assert wrapd(raw[-1].yaw - true[-1].yaw) > 12.0
    assert wrapd(out[-1].yaw - true[-1].yaw) < 1.0
    assert math.hypot(out[-1].x - true[-1].x, out[-1].y - true[-1].y) < 0.3


def test_height_jump_is_caught():
    g, _, _, _ = drive(jump_at=3.0, jump_yaw=0.0, jump_z=1.6)
    assert g.n_jumps == 1 and 'height' in g.check.last_reason


def test_bad_tracking_holds_then_recovers():
    g, true, raw, out = drive(jump_at=2.0, secs=8.0)
    assert g.n_jumps == 1 and not g.bad


def standing_still_while_the_zed_runs(moving):
    """10 Dec 15:45: the car stood by the blue zone, motors on stop; the ZED pose jumped in height and
    then ran off at ~0.5 m/s for 15 s. Returns the guarded pose at the end."""
    g = OdomGuard(Pose2D, TrackingCheck())
    t, rx, out = 0.0, 0.0, None
    z = 0.0
    while t < 20.0:
        g.add_gyro(t, 0.0)
        if t >= 3.0:
            z, rx = 0.15, rx + 0.5 / 15.0          # the camera's pose runs off; the car doesn't move
        out = g.update(t, Pose2D(rx, 0.0, 0.0), z, moving=moving)
        t += 1 / 15.0
    return g, out


def test_motors_on_stop_hold_the_position_while_tracking_is_bad():
    g, out = standing_still_while_the_zed_runs(moving=False)
    assert g.n_jumps >= 1
    assert math.hypot(out.x, out.y) < 0.1
    _, old = standing_still_while_the_zed_runs(moving=None)     # unknown: the old 0.6 m/s cap
    assert old.x > 3.0


def test_grid_keep_mask_stops_mapping_outside_the_court():
    st = start_pose_from_corner('SW', [9.72, 6.38], 0.75)
    arena = ArenaFrame(st, [9.72, 6.38], zone=1.5)
    keep = arena.keep_mask(0.3)
    grid = LiveGrid(-15, -15, 30, 0.1)
    # at the start, looking back through the west wall (-x in odom): a hit 3 m behind
    scan = Scan(np.full(11, 3.0), math.pi - 0.1, 0.02, 0.05, 6.0)
    grid.update(Pose2D(0.0, 0.0, 0.0), scan, 5.0, keep=keep)
    cols = np.nonzero(grid.L != 0)[1]
    assert cols.size
    xs = grid.ox + (cols + 0.5) * grid.res
    assert xs.min() > -0.75 - 0.3 - 0.1          # nothing beyond the wall + margin


def _start_scan(wall_side_, dist=0.75, far=5.6):
    """Pseudo-scan (110 beams over 110 deg) of a car in a corner zone facing along a long wall that is
    `dist` m to one side; the other side is open court `far` m away, ahead the far wall."""
    from sar_mission.core.tracking_check import wall_side  # noqa: F401
    angs = np.radians(np.linspace(-55, 55, 110))
    r = []
    for a in angs:
        lat = math.sin(a)
        side = 'left' if lat > 0 else 'right'
        d = dist if side == wall_side_ else far
        r.append(min(abs(d / lat) if abs(lat) > 1e-3 else 9.0, 9.0 / max(math.cos(a), 1e-3)))
    return r, float(angs[0]), float(angs[1] - angs[0])


def test_start_check_tells_which_side_the_wall_is():
    from sar_mission.core.tracking_check import expected_wall_side, wall_side
    for side in ('left', 'right'):
        r, a0, inc = _start_scan(side)
        assert wall_side(r, a0, inc)[0] == side
    assert expected_wall_side('SW') == 'right' and expected_wall_side('NW') == 'left'
    assert expected_wall_side('NE') == 'right' and expected_wall_side('SE') == 'left'
    # SW start: facing +x with the south wall (y = 0) on the right
    st = start_pose_from_corner('SW', [9.72, 6.38], 0.75)
    assert abs(st.yaw) < 1e-9 and st.y < 6.38 / 2
