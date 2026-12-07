"""Driver speed from poses (the ZED odometry's twist is always 0: 7 Dec)."""
import random

from sar_mission.core.odom_speed import SpeedFromPoses


def feed(speed, secs=3.0, hz=15.0, noise=0.003, seed=0):
    rng = random.Random(seed)
    s = SpeedFromPoses()
    v = 0.0
    for i in range(int(secs * hz)):
        t = i / hz
        v = s.update(t, speed * t + rng.gauss(0, noise), rng.gauss(0, noise))
    return v


def test_driving_reads_its_speed():
    assert abs(feed(0.44) - 0.44) < 0.05
    assert abs(feed(0.25) - 0.25) < 0.05


def test_standing_still_reads_below_the_stuck_speed():
    # driver stuck_speed is 0.05 m/s: a car pushing against a box must still read as stuck
    assert feed(0.0) < 0.05


def test_gap_or_stamps_going_back_restart():
    s = SpeedFromPoses()
    for i in range(10):
        s.update(i / 15.0, 0.03 * i, 0.0)
    assert s.update(5.0, 10.0, 0.0) == 0.0      # 4 s gap: no speed from a jump across it
    assert s.update(4.0, 10.0, 0.0) == 0.0      # stamps went back
