"""Is the camera's position tracking (ZED visual odometry) believable right now?

1 Dec bags: when the camera got about 0.3 m from a wall the ZED pose jumped (14 deg of turn the gyro
didn't see, 0.1-1.6 m of height on a flat floor). Everything mapped after such a jump lands rotated or
shifted: walls drawn twice. This check compares, over the last `window` seconds:
  * the turn the odometry reports with the turn the IMU gyro measured (the gyro can't jump);
  * the height change (the car drives on a flat floor).
A mismatch marks tracking BAD for `hold` seconds; the mapper and the planner skip scans meanwhile.
"""
import math
from collections import deque


def _wrap(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


class TrackingCheck(object):
    def __init__(self, window=1.0, yaw_tol_deg=3.0, yaw_rel=0.15, z_tol=0.10, hold=2.0):
        self.window = window
        self.yaw_tol = math.radians(yaw_tol_deg)
        self.yaw_rel = yaw_rel          # fast turns: allow this fraction of the gyro turn as well
        self.z_tol = z_tol
        self.hold = hold
        self.gyro = deque()             # (t, integrated gyro yaw)
        self.odom = deque()             # (t, yaw, z)
        self.gyro_yaw = 0.0
        self.t_gyro = None
        self.bad_until = -1e18
        self.events = 0
        self.last_reason = ''

    def add_gyro(self, t, wz):
        """IMU angular velocity about the vertical axis (rad/s), stamped t (s)."""
        if self.t_gyro is not None and 0.0 < t - self.t_gyro < 0.5:
            self.gyro_yaw += wz * (t - self.t_gyro)
        self.t_gyro = t
        self.gyro.append((t, self.gyro_yaw))
        while self.gyro and self.gyro[0][0] < t - 3.0 * self.window:
            self.gyro.popleft()

    def _gyro_at(self, t):
        g = self.gyro
        if not g or t < g[0][0] or t > g[-1][0] + 0.2:
            return None
        lo, hi = 0, len(g) - 1          # binary search, then linear interpolation
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if g[mid][0] <= t:
                lo = mid
            else:
                hi = mid
        (t0, y0), (t1, y1) = g[lo], g[hi]
        if t1 <= t0:
            return y0
        f = min(max((t - t0) / (t1 - t0), 0.0), 1.0)
        return y0 + f * (y1 - y0)

    def add_odom(self, t, yaw, z):
        """Odometry pose (yaw rad, height m) stamped t. Returns True while tracking looks fine."""
        self.odom.append((t, yaw, z))
        while len(self.odom) > 2 and self.odom[1][0] <= t - self.window:
            self.odom.popleft()
        t0, yaw0, z0 = self.odom[0]
        reason = ''
        if t - t0 >= 0.5 * self.window:
            if abs(z - z0) > self.z_tol:
                reason = 'height changed %.2f m in %.1f s' % (z - z0, t - t0)
            g0, g1 = self._gyro_at(t0), self._gyro_at(t)
            if g0 is not None and g1 is not None:
                d_odom = _wrap(yaw - yaw0)
                d_gyro = g1 - g0
                if abs(d_odom - d_gyro) > self.yaw_tol + self.yaw_rel * abs(d_gyro):
                    reason = 'turned %.1f deg, gyro %.1f deg' % (math.degrees(d_odom), math.degrees(d_gyro))
        if reason:
            if t >= self.bad_until:
                self.events += 1
                self.last_reason = reason
            self.bad_until = t + self.hold
        return t >= self.bad_until

    def ok(self, t):
        return t >= self.bad_until


class OdomGuard(object):
    """Odometry with the ZED's tracking jumps taken out.

    guarded = G o raw, with G = identity until the first jump. While TrackingCheck says BAD, the pose
    is dead-reckoned from where it was at the start of the check window: heading from the gyro, and
    the distance the odometry moved, capped at v_max (a jump moves the pose far faster than the car
    can drive). When tracking is good again, G is reset so the guarded pose carries on from the
    dead-reckoned one: the 14 deg turn of a jump never reaches the map.
    Pose objects need .x .y .yaw and a constructor Pose(x, y, yaw) (core/geometry.Pose2D)."""

    def __init__(self, pose_cls, check=None, v_max=0.6):
        self.P = pose_cls
        self.check = check or TrackingCheck()
        self.v_max = v_max
        self.G = (0.0, 0.0, 0.0)                    # correction: guarded = G o raw
        self.hist = deque()                         # (t, guarded pose, gyro yaw) of good updates
        self.dr = None                              # dead-reckoned pose while BAD
        self.last = None                            # (t, raw) of the previous update
        self.bad = False
        self.n_jumps = 0

    def add_gyro(self, t, wz):
        self.check.add_gyro(t, wz)

    def _apply(self, G, p):
        c, s = math.cos(G[2]), math.sin(G[2])
        return self.P(G[0] + c * p.x - s * p.y, G[1] + s * p.x + c * p.y, _wrap(G[2] + p.yaw))

    def _solve(self, want, raw):
        """G with G o raw = want."""
        yaw = _wrap(want.yaw - raw.yaw)
        c, s = math.cos(yaw), math.sin(yaw)
        return (want.x - (c * raw.x - s * raw.y), want.y - (s * raw.x + c * raw.y), yaw)

    def update(self, t, raw, z=0.0):
        """raw odometry pose at time t (s) -> guarded pose."""
        ok = self.check.add_odom(t, raw.yaw, z)
        prev = self.last
        self.last = (t, raw)
        if not ok:
            if not self.bad:
                # entering BAD: carry on from the last good pose (the jump is in this update)
                self.bad = True
                self.n_jumps += 1
                if self.hist:
                    start = self.hist[-1]
                else:
                    start = (t, self._apply(self.G, raw), self.check.gyro_yaw)
                self.dr = (start[1], start[2])
                # this update's own motion, capped: the step below uses prev -> raw
            pose0, gyro0 = self.dr
            g = self.check.gyro_yaw
            yaw = _wrap(pose0.yaw + (g - gyro0))
            step = 0.0
            if prev is not None:
                dt = max(t - prev[0], 0.0)
                dx, dy = raw.x - prev[1].x, raw.y - prev[1].y
                along = dx * math.cos(prev[1].yaw) + dy * math.sin(prev[1].yaw)
                step = math.copysign(min(math.hypot(dx, dy), self.v_max * dt), along)
            out = self.P(pose0.x + step * math.cos(yaw), pose0.y + step * math.sin(yaw), yaw)
            self.dr = (out, g)
            return out
        if self.bad:
            # good again: carry on from the dead-reckoned pose
            self.bad = False
            self.G = self._solve(self.dr[0], raw)
            self.dr = None
        out = self._apply(self.G, raw)
        self.hist.append((t, out, self.check.gyro_yaw))
        while self.hist and self.hist[0][0] < t - 3.0 * self.check.window:
            self.hist.popleft()
        return out


def expected_wall_side(corner, heading='edge'):
    """Which side of the car the long wall should be on at the start, for heading 'edge'
    (facing along the long wall into the court): SW and NE -> 'right', NW and SE -> 'left'.
    'cw' (going round clockwise along the wall): the wall is always on the left; 'ccw': on the right."""
    if str(heading) == 'cw':
        return 'left'
    if str(heading) == 'ccw':
        return 'right'
    if str(heading) != 'edge':
        return None
    return {'SW': 'right', 'NE': 'right', 'NW': 'left', 'SE': 'left'}.get(str(corner).upper())


def wall_side(ranges, angle_min, angle_increment, near=2.5, lo_deg=25.0, hi_deg=60.0):
    """From one depth pseudo-scan with the car standing in its start zone: which side has a wall
    running along the car. Looks at the beams 25-60 deg to each side; a wall 0.5-1 m to that side
    returns ranges of about 0.6-2 m there, the open court several metres.
    Returns ('left' | 'right' | None, left median range, right median range)."""
    import numpy as np
    r = np.asarray(ranges, dtype=float)
    a = np.degrees(angle_min + angle_increment * np.arange(r.size))
    r = np.where(np.isfinite(r), r, 10.0)
    left = r[(a >= lo_deg) & (a <= hi_deg)]
    right = r[(a <= -lo_deg) & (a >= -hi_deg)]
    if left.size < 3 or right.size < 3:
        return None, None, None
    ml, mr = float(np.median(left)), float(np.median(right))
    side = None
    if mr < near and ml > mr + 1.0:
        side = 'right'
    elif ml < near and mr > ml + 1.0:
        side = 'left'
    return side, ml, mr
