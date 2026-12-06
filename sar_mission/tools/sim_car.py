"""Simulated RC car kinematics, optionally WONKY, shared by the offline simulators.

wonky=True models what a cheap RC car does that the planner doesn't know about:
  * every time the steering changes, the real turn radius comes out 0.8-1.25x the nominal one;
  * left and right lock differ (fixed per run, up to +-12%);
  * the steering servo lags 0.35 s behind the command;
  * 'straight' isn't straight: a small random curvature per straight stretch;
  * speed varies +-20% per start, and every start lurches (1.6x speed for 0.4 s);
  * small random heading jitter (wheel slip on tiles).

lag_on/lag_off/accel_time/decel_time model the throttle response measured on the real car
(bags of 30 Nov, tools/bag_report.py): it starts moving ~1 s after a go command, and after a stop
(or reverse) command it keeps rolling ~0.4 s, then slows to a stop over ~0.8 s (0.3-0.4 m in all).
All zero = the old instant response.
"""
import math
from collections import deque

from sar_mission.core.geometry import wrap


class SimCar(object):
    def __init__(self, rng, radius=1.65, speed=0.35, wonky=True, dt=0.05, reverse=False,
                 lag_on=0.0, lag_off=0.0, accel_time=0.0, decel_time=0.0, lag_rev=None):
        self.rng = rng
        self.R = radius
        self.v_nom = speed
        self.wonky = wonky
        self.dt = dt
        self.reverse = reverse
        asym = rng.uniform(-0.12, 0.12) if wonky else 0.0
        self.R_left, self.R_right = radius * (1 + asym), radius * (1 - asym)
        self.lag = deque([0] * (int(0.35 / dt) if wonky else 0))
        self.steer_actual = 0
        self.radius_factor = 1.0
        self.drift = 0.0
        self.level_prev = 0
        self.v_factor = 1.0
        self.lurch_until = -1.0
        self.lag_on, self.lag_off = lag_on, lag_off
        # reverse from a stop: 0.55 s on the car (manual drive 3 Dec, 11 reverses), quicker than a forward go
        self.lag_rev = lag_on if lag_rev is None else lag_rev
        self.accel_time, self.decel_time = accel_time, decel_time
        self.cmd_level = 0            # level as last commanded
        self.cmd_since = -1e9         # when it was commanded
        self.eff_level = 0            # level the drivetrain is acting on (after the lag)
        self.v_act = 0.0              # actual speed (throttle-lag model)

    def step(self, t, level, steer):
        """Command (level, steer) -> (v, yaw_rate) the car actually does this step."""
        self.lag.append(steer)
        s = self.lag.popleft() if self.lag else steer
        if s != self.steer_actual:
            self.steer_actual = s
            if self.wonky:
                self.radius_factor = self.rng.uniform(0.8, 1.25)
                self.drift = self.rng.normal(0, 0.03) if s == 0 else 0.0
        if self.lag_on > 0 or self.lag_off > 0:
            level = self._lagged(t, level)
        if level != 0 and self.level_prev == 0 and self.wonky:
            self.v_factor = self.rng.uniform(0.8, 1.2)
            self.lurch_until = t + 0.4
        self.level_prev = level
        if self.lag_on > 0 or self.lag_off > 0:
            if level < 0 and not self.reverse:
                level = 0         # the ESC treats it as neutral/brake: the car rolls to a stop
            v_tgt = 0.0 if level == 0 else self.v_nom * (2.0 if level == 2 else 1.0) * (-1.0 if level < 0 else 1.0)
            if self.wonky and level != 0:
                v_tgt *= self.v_factor
            up = self.v_nom * self.dt / max(self.accel_time, self.dt)
            down = self.v_nom * self.dt / max(self.decel_time, self.dt)
            if abs(v_tgt) > abs(self.v_act) and v_tgt * self.v_act >= 0:
                self.v_act = math.copysign(min(abs(v_tgt), abs(self.v_act) + up), v_tgt)
            else:
                step = down
                self.v_act = v_tgt if abs(v_tgt - self.v_act) <= step else self.v_act + math.copysign(step, v_tgt - self.v_act)
            v = self.v_act
            if abs(v) < 1e-6:
                return 0.0, 0.0
        else:
            if level == 0 or (level < 0 and not self.reverse):
                return 0.0, 0.0
            v = self.v_nom * (2.0 if level == 2 else 1.0) * (-1.0 if level < 0 else 1.0)
            if self.wonky:
                v *= self.v_factor * (1.6 if t < self.lurch_until else 1.0)
        if self.steer_actual == 0:
            k = self.drift
        else:
            r = (self.R_left if self.steer_actual > 0 else self.R_right) * self.radius_factor
            k = self.steer_actual / r
        w = v * k
        if self.wonky:
            w += self.rng.normal(0, math.radians(2.0))
        return v, w


    def _lagged(self, t, level):
        """Command level -> level the drivetrain acts on: a go takes lag_on, a stop lag_off."""
        if level != self.cmd_level:
            self.cmd_level, self.cmd_since = level, t
        if level != 0 and self.eff_level == 0:
            wait = self.lag_rev if level < 0 else self.lag_on
        else:
            wait = self.lag_off
        if level != self.eff_level and t - self.cmd_since >= wait:
            self.eff_level = level
        return self.eff_level


def integrate(pose, v, w, dt):
    pose.x += v * math.cos(pose.yaw) * dt
    pose.y += v * math.sin(pose.yaw) * dt
    pose.yaw = wrap(pose.yaw + w * dt)
