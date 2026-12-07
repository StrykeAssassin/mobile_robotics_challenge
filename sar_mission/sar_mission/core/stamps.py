"""Message stamps that stay on one clock.

7 Dec bags: 12-14 s after launch the ZED IMU's header stamps stepped 0.38 s (16:38 run) and 1.13 s (13:14
run) ahead of the time the messages arrived, and stayed there; the odometry and depth stamps did not.
Everything that pairs IMU readings with odometry or depth frames by stamp then paired readings up to a
second apart: TrackingCheck saw "turned 3.4 deg, gyro 0.2 deg" on ordinary turns (46 and 12 false jumps,
the guard dead-reckoning 48-69% of the time) and depth_scan took the floor tilt from the wrong moment or
found none. ClockStep takes such a step back out.
"""
from collections import deque


class ClockStep(object):
    """Removes sudden steps from one stream's stamps, using the time each message arrived.

    offset = stamp - arrival. Its usual value (`ref`) is the median over the first `settle` messages.
    The median over the last `window` messages that differs from `ref` by more than `step` is a clock
    step: from then on `correction` = that difference is taken off every stamp, so the stream stays on
    the clock it started on (the one the other ZED topics use). Arrival jitter (the executor can deliver
    late) never moves a median of many messages by `step`; a real step moves all of them.
    """

    def __init__(self, settle=100, window=60, step=0.15):
        self.settle = settle
        self.window = window
        self.step = step
        self.first = []
        self.recent = deque(maxlen=window)
        self.ref = None
        self.correction = 0.0
        self.steps = 0

    @staticmethod
    def _median(v):
        s = sorted(v)
        n = len(s)
        return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])

    def __call__(self, stamp, arrival):
        """Stamp (s) of a message that arrived at `arrival` (s, local clock) -> the stamp on the stream's
        own starting clock."""
        if stamp <= 0.0:                           # unstamped (the first ZED IMU messages): arrival time
            return arrival
        off = stamp - arrival
        if self.ref is None:
            self.first.append(off)
            if len(self.first) >= self.settle:
                self.ref = self._median(self.first)
                self.first = []
            return stamp
        self.recent.append(off)
        if len(self.recent) >= self.window // 2:
            d = self._median(self.recent) - self.ref
            if abs(d - self.correction) > self.step:
                self.correction = d if abs(d) > self.step else 0.0
                self.steps += 1
        return stamp - self.correction
