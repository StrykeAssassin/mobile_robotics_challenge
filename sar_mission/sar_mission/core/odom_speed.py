"""The car's speed from how far its pose moved.

7 Dec bags: the twist (speed) in /zed/zed_node/odom, and so in /sar/odom, is 0 in every message. The
driver took its speed from it, so its stuck check ("commanded forward but not moving" for stuck_time)
fired after every 3 s of driving: 10 times in the first 110 s of the 16:38 run, each time with the car
having moved 0.35-1.6 m in the 3 s before, and each one flipped the side the driver prefers. The offline
simulator always gave the driver speed from movement, which is why it never showed.
"""
import math
from collections import deque


class SpeedFromPoses(object):
    """Speed (m/s) over the last `window` s of poses. The ZED odometry runs at ~15 Hz; 0.5 s smooths its
    jitter (a few mm a frame standing still) and still reacts well inside the driver's 3 s stuck time."""

    def __init__(self, window=0.5, max_gap=1.0):
        self.window = window
        self.max_gap = max_gap
        self.hist = deque()

    def update(self, t, x, y):
        """Pose (x, y) at time t (s) -> speed (m/s) over the last `window` s; 0 until there is history."""
        if self.hist and (t < self.hist[-1][0] or t - self.hist[-1][0] > self.max_gap):
            self.hist.clear()                    # stamps went back, or a gap: start again
        self.hist.append((t, x, y))
        while len(self.hist) > 2 and self.hist[1][0] <= t - self.window:
            self.hist.popleft()
        t0, x0, y0 = self.hist[0]
        dt = t - t0
        if dt < 0.5 * self.window:
            return 0.0
        return math.hypot(x - x0, y - y0) / dt
