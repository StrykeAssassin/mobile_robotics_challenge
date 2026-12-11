import math

from sar_mission.core.driver import DriverLogic, DriverParams
from sar_mission.core.geometry import Pose2D
from sar_mission.core.scan_utils import Scan


def wall_scan(dist=0.35):
    """A wall dist ahead across the whole view: every arc is blocked."""
    a0, da = -math.radians(55), math.radians(1.0)
    return Scan([dist / max(math.cos(a0 + i * da), 0.3) for i in range(111)], a0, da, 0.1, 6.0)


def frozen_driver(after):
    # something remembered right behind the car (a mapped piece at a wrong pose): no normal reverse
    fence = [(-0.55 + 0.05 * i, -0.4 + 0.05 * j) for i in range(3) for j in range(17)]
    dp = DriverParams(reverse_allowed=True, reverse_after=4.0, frozen_reverse_after=after, reverse_time=0.8)
    d = DriverLogic(dp, fence=fence)
    d.set_path([(0.0, 0.0), (3.0, 0.0)])
    return d


def run(d, secs):
    out, t = [], 0.0
    while t < secs:
        sc = wall_scan()
        d.remember(t, Pose2D(0.0, 0.0, 0.0), sc)
        o = d.update(t, Pose2D(0.0, 0.0, 0.0), 0.0, sc)
        out.append((t, o.status, o.speed))
        t += 0.1
    return out


def test_off_by_default_stays_frozen():
    out = run(frozen_driver(0.0), 40.0)
    assert not any(s == 'reversing_blind' for _, s, _ in out)


def test_blind_reverse_after_the_wait_then_waits_again():
    out = run(frozen_driver(20.0), 50.0)
    starts = [t for (t, s, _), (_, s0, _) in zip(out[1:], out[:-1]) if s == 'reversing_blind' and s0 != s]
    assert starts and starts[0] > 20.0
    assert all(sp == -1 for _, s, sp in out if s == 'reversing_blind')
    assert len(starts) <= 3


def test_hard_stop_freeze_also_counts():
    # nothing remembered (arcs look clear) but the raw front sector is under stop_dist: the hard stop
    dp = DriverParams(reverse_allowed=True, frozen_reverse_after=20.0, reverse_time=0.8)
    d = DriverLogic(dp)
    d.set_path([(0.0, 0.0), (3.0, 0.0)])
    st = []
    for k in range(300):
        st.append(d.update(k * 0.1, Pose2D(0.0, 0.0, 0.0), 0.0, wall_scan()).status)
    assert 'reversing_blind' in st and st.index('reversing_blind') >= 200
