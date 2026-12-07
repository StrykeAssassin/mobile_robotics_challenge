"""The coloured tape squares of the corner zones as landmarks for the localizer.

The depth scan sees 110 deg ahead to ~4 m, and in the open middle of the court often too little of the
map to correct the pose (7 Dec: the localizer "held" every 10-20 s). The four corner zones are taped
squares (1.5 x 1.5 m) of known colour at known places, so floor pixels of a zone's colour seen from the
car tell the localizer where the car is relative to that corner: near the start, the corner turns of
the route, and the exit zone, where ending inside the right square scores.

exit_detector finds the floor pixels of each colour and publishes them in the car frame
(/sar/mat_points); MapLocalizer.correct_zones weights its particles by how close those points land to
the outline of that colour's square.

What else on the floor has these colours decides what can be trusted (2 Dec: the camera read the
court's red floor lines and the red tape round the cones as red zones), so:
  - only zone_colours are used (default yellow, blue, green: red is the court lines' colour);
  - points are kept only near where the current pose says the outline is (gate); a frame of points that
    mostly misses the outline even there is not used at all (a stray yellow-ish patch, the wood floor).
"""
import numpy as np


class ZoneOutlines(object):
    """Axis-aligned squares in the arena frame, one per colour: colour -> (cx, cy, half_x, half_y)."""

    def __init__(self, zones):
        self.zones = dict((str(c).lower(), tuple(float(v) for v in z)) for c, z in zones.items())

    @classmethod
    def from_exits(cls, exits, size=1.5, colours=None):
        """exits: colour -> (x, y) zone centres (course file), or colour -> (x, y, size_x, size_y)."""
        out = {}
        for c, e in (exits or {}).items():
            c = str(c).lower()
            if colours is not None and c not in colours:
                continue
            sx = float(e[2]) if len(e) > 2 else size
            sy = float(e[3]) if len(e) > 3 else size
            out[c] = (float(e[0]), float(e[1]), sx / 2.0, sy / 2.0)
        return cls(out)

    def __contains__(self, colour):
        return colour in self.zones

    def dist(self, colour, x, y):
        """Distance (m) from points (x, y) (arrays, any shape) to the outline of `colour`'s square."""
        cx, cy, hx, hy = self.zones[colour]
        ax = np.abs(np.asarray(x) - cx) - hx
        ay = np.abs(np.asarray(y) - cy) - hy
        outside = np.hypot(np.maximum(ax, 0.0), np.maximum(ay, 0.0))
        inside = np.minimum(-ax, -ay)
        return np.where((ax > 0) | (ay > 0), outside, inside)


def to_arena(pose_xyyaw, pts):
    """Car-frame points (M, 2) -> arena points for one pose (x, y, yaw) or many poses (N, 3) -> (N, M)."""
    P = np.atleast_2d(np.asarray(pose_xyyaw, dtype=float))
    c, s = np.cos(P[:, 2])[:, None], np.sin(P[:, 2])[:, None]
    px, py = pts[:, 0][None, :], pts[:, 1][None, :]
    return P[:, 0:1] + c * px - s * py, P[:, 1:2] + s * px + c * py


def usable_points(outlines, colour, pts, est, poses=None, gate=0.6, on_dist=0.15, min_points=15, min_on=0.5):
    """The points of one colour worth weighting the particles with, or None.

    pts: (M, 2) car frame. est: (x, y, yaw) current estimate; poses: (K, 3) other likely poses (a few
    particles). Keeps the points that land within `gate` of the outline at the estimate; uses them only
    if there are min_points of them and, at the best of est and `poses`, at least min_on of them lie
    within on_dist of the outline: a real view of the tape, not floor colour noise. (The best pose, not
    the estimate: the estimate is what is off, by up to the gate.)"""
    if colour not in outlines or pts is None or len(pts) < min_points:
        return None, 0.0
    X, Y = to_arena(est, pts)
    near = outlines.dist(colour, X[0], Y[0]) < gate
    if np.count_nonzero(near) < min_points:
        return None, 0.0
    cand = np.atleast_2d(np.asarray(est, dtype=float))
    if poses is not None and len(poses):
        cand = np.vstack([cand, np.asarray(poses, dtype=float)])
    Xc, Yc = to_arena(cand, pts[near])
    on = float(np.max(np.mean(outlines.dist(colour, Xc, Yc) < on_dist, axis=1)))
    if on < min_on:
        return None, on
    return pts[near], on
