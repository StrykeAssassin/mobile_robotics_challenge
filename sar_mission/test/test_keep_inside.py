"""11 Dec: the localizer never believes the car is (much) outside the court (keep_inside)."""
import math
import os

import numpy as np

from sar_mission.core.course import course_prior, load_course
from sar_mission.core.geometry import ArenaFrame, Pose2D
from sar_mission.core.localizer import LocalizerParams, MapLocalizer

COURSE = os.path.join(os.path.dirname(__file__), '..', 'config', 'course_squash.yaml')


def make(**kw):
    pm = course_prior(load_course(COURSE), res=0.05)
    start = Pose2D(9.19, 0.38, math.pi)                       # blue zone, facing along the south wall
    loc = MapLocalizer(pm, ArenaFrame(start, arena_size=[9.72, 6.38]), LocalizerParams(**kw),
                       rng=np.random.RandomState(0))
    loc.predict(Pose2D(0.0, 0.0, 0.0), 0.0)
    return loc


def drift_south(loc):
    """Raw odometry drifting 1.4 m 'south' (through the south wall), with no scan correction (holding)."""
    t = 0.0
    for k in range(1, 29):
        t += 0.1
        loc.predict(Pose2D(0.0, 0.05 * k, 0.0), t)           # odom left of the car = arena south here
    return loc.raw_to_arena(Pose2D(0.0, 1.4, 0.0))


def test_off_the_estimate_goes_through_the_wall():
    pose = drift_south(make())
    assert pose.y < -1.0


def test_on_the_estimate_and_particles_stay_within_the_margin():
    loc = make(keep_inside=True, inside_particles=True, inside_margin=-0.15)
    pose = drift_south(loc)
    assert pose.y >= -0.15 - 1e-9
    assert loc.P[:, 1].min() >= -0.15 - 1e-9
    assert loc.P[:, 0].max() <= 9.72 + 0.15 + 1e-9
