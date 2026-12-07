"""ZED IMU stamps that step ahead mid-run (7 Dec bags): ClockStep takes the step out, so the jump check
stops seeing ordinary turns as tracking jumps."""
import math
import random

from sar_mission.core.geometry import Pose2D
from sar_mission.core.stamps import ClockStep
from sar_mission.core.tracking_check import OdomGuard, TrackingCheck


def weave(step_at=12.0, step=1.13, fix=True, secs=60.0, seed=0):
    """Car at 0.4 m/s weaving left and right (0.5 rad/s, 3 s each way); the IMU's header stamps jump
    `step` s ahead at `step_at`. Both stamp the moment of capture (the odometry arrives 0.12 s later,
    the IMU within a few ms). Returns (guard, clock, fraction of the time the guard distrusted the ZED)."""
    rng = random.Random(seed)
    g = OdomGuard(Pose2D, TrackingCheck())
    clock = ClockStep()
    x = y = yaw = 0.0
    dt_imu, dt_odom = 1 / 180.0, 1 / 15.0
    t, next_odom = 0.0, 0.0
    n = bad = 0
    while t < secs:
        w = 0.5 if int(t / 3.0) % 2 else -0.5
        arrival = t + abs(rng.gauss(0.0, 0.004))
        stamp = t + (step if t >= step_at else 0.0)
        g.add_gyro(clock(stamp, arrival) if fix else stamp, w)
        yaw += w * dt_imu
        x += 0.4 * math.cos(yaw) * dt_imu
        y += 0.4 * math.sin(yaw) * dt_imu
        t += dt_imu
        if t >= next_odom:
            next_odom += dt_odom
            g.update(t, Pose2D(x, y, yaw), 0.0)
            n += 1
            bad += g.bad
    return g, clock, bad / float(n)


def test_step_in_imu_stamps_makes_false_jumps_without_the_fix():
    for step in (0.38, 1.13):
        _, _, bad = weave(step=step, fix=False)
        assert bad > 0.3                   # 7 Dec: the guard dead-reckoned 48-69% of the time


def test_clock_step_removes_the_false_jumps():
    for step in (0.38, 1.13):
        g, clock, bad = weave(step=step)
        assert g.n_jumps <= 1              # at most one, at the step itself (the guard holds 2 s)
        assert bad < 0.06
        assert abs(clock.correction - step) < 0.05


def test_no_step_no_correction():
    g, clock, bad = weave(step_at=1e9)
    assert g.n_jumps == 0 and bad == 0.0 and clock.steps == 0 and clock.correction == 0.0


def test_late_deliveries_are_not_a_step():
    c = ClockStep()
    for i in range(1, 2000):
        t = i / 180.0
        late = 0.3 if i % 50 == 0 else 0.002          # the executor delivers some messages late
        assert abs(c(t, t + late) - t) < 1e-9
    assert c.steps == 0


def test_unstamped_message_uses_arrival():
    assert ClockStep()(0.0, 123.4) == 123.4
