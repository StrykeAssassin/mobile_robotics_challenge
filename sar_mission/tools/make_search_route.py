#!/usr/bin/env python3
"""Coverage routes for the squash court: one per start corner, written into the course file, so the car
can start in any corner (start_corner:=auto finds which on the map).

For each start corner:
  1. candidate card spots: leaning on every side of every piece, along the walls, and on open floor;
  2. viewpoints: legal car poses on a grid (8 headings) and the cards each one can read (in view,
     0.4-3.5 m, facing the camera within 60 deg, not hidden behind a piece taller than 0.3 m);
  3. a graph of Dubins links (turn radius --radius) between viewpoints that stay legal all the way:
     --wall-clear from the walls, --piece-clear from the pieces, out of the other three corner zones;
     only the part of the graph the car can get anywhere in and back out of is kept;
  4. a greedy tour from the start mark: always the next viewpoint with the most new cards per metre.

6 Dec: the court is too tight for wider turns: at 1.45 m the NE route shrinks to half the court, and at
1.6 m (or keeping 0.55 m from the pieces, to leave room for cards leaning on them, or a 0.2 m margin for
the car running wide on curves) no corner but SW has a route at all. So 1.3 m, the planner's radius.

    python3 tools/make_search_route.py --write                # all four corners, into the course file
    python3 tools/make_search_route.py --corner NE            # one corner, print only
"""
import argparse
import heapq
import math
import os
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from sar_mission.core.course import load_course, piece_outline_points  # noqa: E402

HALF_FOV, RMIN, RMAX, FACE = math.radians(50), 0.4, 3.5, math.radians(60)
ZONE = 1.5
CORNERS = ('SW', 'SE', 'NE', 'NW')
BEGIN = '# ---- search routes: written by tools/make_search_route.py ----'


# ------------------------------------------------------------------------------------------------
def piece_polygon(o):
    if o['type'] == 'cone':
        return [(o['x'] + o['sx'] / 2 * math.cos(a), o['y'] + o['sx'] / 2 * math.sin(a))
                for a in np.linspace(0, 2 * math.pi, 12, endpoint=False)]
    a, hx, hy = o.get('yaw', 0.0), o['sx'] / 2, o['sy'] / 2
    return [(o['x'] + dx * math.cos(a) - dy * math.sin(a), o['y'] + dx * math.sin(a) + dy * math.cos(a))
            for dx, dy in ((-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy))]


def candidate_cards(c, W, H, outline):
    cards = []
    for o in c['obstacles']:
        for k in range(4):
            a = o.get('yaw', 0.0) + k * math.pi / 2
            r = (o['sx'] if k % 2 == 0 else o['sy']) / 2 + 0.25
            x, y = o['x'] + r * math.cos(a), o['y'] + r * math.sin(a)
            if 0.3 < x < W - 0.3 and 0.3 < y < H - 0.3:
                cards.append((x, y, a, 'piece'))
    for x in np.arange(2.0, W - 1.7, 1.0):
        cards += [(x, 0.3, math.pi / 2, 'wall'), (x, H - 0.3, -math.pi / 2, 'wall')]
    for y in np.arange(2.4, H - 2.0, 0.8):
        cards += [(0.3, y, 0.0, 'wall'), (W - 0.3, y, math.pi, 'wall')]
    for x in np.arange(1.5, W - 1.4, 1.0):
        for y in np.arange(1.2, H - 1.1, 1.0):
            if np.min(np.hypot(outline[:, 0] - x, outline[:, 1] - y)) > 0.45:
                cards += [(x, y, k * math.pi / 2, 'floor') for k in range(4)]
    return cards


def readable(cards, polys, pose):
    """Which cards a camera at `pose` (car centre, heading) can read."""
    px, py, h = pose
    cx, cy = px + 0.2 * math.cos(h), py + 0.2 * math.sin(h)
    X, Y, F = cards[:, 0], cards[:, 1], cards[:, 2]
    dx, dy = X - cx, Y - cy
    d = np.hypot(dx, dy)
    ang = lambda a: np.abs((a + np.pi) % (2 * np.pi) - np.pi)
    ok = (d > RMIN) & (d < RMAX) & (ang(np.arctan2(dy, dx) - h) <= HALF_FOV) & (ang(np.arctan2(-dy, -dx) - F) <= FACE)
    if not ok.any():
        return ok
    qx, qy = X - 0.12 * np.cos(F), Y - 0.12 * np.sin(F)        # just in front of the card
    for P in polys:
        for i in range(len(P)):
            (ax, ay), (bx, by) = P[i], P[(i + 1) % len(P)]
            c1 = (ay - cy) * (qx - cx) - (qy - cy) * (ax - cx)
            c2 = (by - cy) * (qx - cx) - (qy - cy) * (bx - cx)
            c3 = (ay - cy) * (bx - ax) - (by - ay) * (ax - cx)
            c4 = (ay - qy) * (bx - ax) - (by - ay) * (ax - qx)
            ok &= ~(((c1 > 0) != (c2 > 0)) & ((c3 > 0) != (c4 > 0)))
    return ok


# ------------------------------------------------------------------------------------------------
def mod2pi(a):
    return a % (2 * math.pi)


def dubins(q0, q1, r, step=0.1):
    """Shortest Dubins path q0 -> q1 (x, y, heading) with turn radius r: (length, sampled poses)."""
    dx, dy = q1[0] - q0[0], q1[1] - q0[1]
    d = math.hypot(dx, dy) / r
    th = mod2pi(math.atan2(dy, dx))
    a, b = mod2pi(q0[2] - th), mod2pi(q1[2] - th)
    sa, sb, ca, cb, cab = math.sin(a), math.sin(b), math.cos(a), math.cos(b), math.cos(a - b)
    best = None
    cands = []
    pl = 2 + d * d - 2 * cab + 2 * d * (sa - sb)
    if pl >= 0:
        t = math.atan2(cb - ca, d + sa - sb)
        cands.append(('LSL', mod2pi(-a + t), math.sqrt(pl), mod2pi(b - t)))
    pr = 2 + d * d - 2 * cab + 2 * d * (sb - sa)
    if pr >= 0:
        t = math.atan2(ca - cb, d - sa + sb)
        cands.append(('RSR', mod2pi(a - t), math.sqrt(pr), mod2pi(-b + t)))
    plr = -2 + d * d + 2 * cab + 2 * d * (sa + sb)
    if plr >= 0:
        p = math.sqrt(plr)
        t = math.atan2(-ca - cb, d + sa + sb) - math.atan2(-2, p)
        cands.append(('LSR', mod2pi(-a + t), p, mod2pi(-mod2pi(b) + t)))
    prl = d * d - 2 + 2 * cab - 2 * d * (sa + sb)
    if prl >= 0:
        p = math.sqrt(prl)
        t = math.atan2(ca + cb, d - sa - sb) - math.atan2(2, p)
        cands.append(('RSL', mod2pi(a - t), p, mod2pi(b - t)))
    for w, t, p, q in cands:
        if best is None or t + p + q < best[0]:
            best = (t + p + q, w, (t, p, q))
    if best is None:
        return None, None
    L, w, segs = best
    x, y, h = q0
    pts = [(x, y, h, 0)]
    for ch, sl in zip(w, segs):
        n = max(1, int(sl * r / step))
        for _ in range(n):
            ds = sl / n
            if ch == 'S':
                x += ds * r * math.cos(h)
                y += ds * r * math.sin(h)
            else:
                s = 1 if ch == 'L' else -1
                nh = h + s * ds
                x += s * r * (math.sin(nh) - math.sin(h))
                y -= s * r * (math.cos(nh) - math.cos(h))
                h = nh
            pts.append((x, y, h, 0 if ch == 'S' else (1 if ch == 'L' else -1)))
    return L * r, pts


# ------------------------------------------------------------------------------------------------
class Court:
    def __init__(self, course, corner, args):
        self.c = course
        self.W, self.H = course['arena_size']
        self.corner = corner
        self.start = course['starts'][corner]
        self.args = args
        self.outline = np.array(piece_outline_points(course, 0.03))
        self.polys = [piece_polygon(o) for o in course['obstacles'] if o.get('h', 1.0) >= 0.3]
        W, H = self.W, self.H
        ZX, ZY = course.get('zone_size') or (ZONE, ZONE)      # 8 Dec: measured 1.065 x 0.755 m
        boxes = {'SW': (0, 0, ZX, ZY), 'SE': (W - ZX, 0, W, ZY),
                 'NE': (W - ZX, H - ZY, W, H), 'NW': (0, H - ZY, ZX, H)}
        # 8 Dec: the car may drive through the other coloured zones once it has started (--zones-free)
        self.zones = [] if getattr(args, 'zones_free', False) else [boxes[k] for k in CORNERS if k != corner]
        g = 0.05
        self.g = g
        xs, ys = np.arange(0, W + 1e-9, g), np.arange(0, H + 1e-9, g)
        XX, YY = np.meshgrid(xs, ys, indexing='ij')
        ok = np.minimum.reduce([XX, W - XX, YY, H - YY]) >= args.wall_clear
        m = args.zone_margin
        for (x0, y0, x1, y1) in self.zones:
            ok &= ~((XX > x0 - m) & (XX < x1 + m) & (YY > y0 - m) & (YY < y1 + m))
        clear, near = np.ones_like(ok), np.ones_like(ok)
        for (px, py) in self.outline:
            d = np.hypot(XX - px, YY - py)
            clear &= d >= args.piece_clear
            near &= d >= args.start_piece_clear
        self.legal_grid = ok & clear
        self.piece_grid = near           # leaving the start zone: walls and zones relaxed, pieces kept clear

    def legal(self, x, y, grid=None):
        grid = self.legal_grid if grid is None else grid
        i, j = int(round(x / self.g)), int(round(y / self.g))
        return 0 <= i < grid.shape[0] and 0 <= j < grid.shape[1] and grid[i, j]

    def path_ok(self, pts, from_start=False):
        o = self.args.overshoot
        for (x, y, h, s) in pts:
            if from_start and math.hypot(x - self.start.x, y - self.start.y) < 1.2:
                if not self.legal(x, y, self.piece_grid):
                    return False
                continue
            if not self.legal(x, y):
                return False
            # on a curve, the car turning late (steering lag) runs wide: that wider line must be legal too
            if s and o > 0 and not self.legal(x + s * o * math.sin(h), y - s * o * math.cos(h)):
                return False
        return True


_C = None


def _init(court):
    global _C
    _C = court


def _edges_from(i):
    C, nodes = _C, _C.nodes
    P = np.array([(v[0], v[1]) for v in nodes])
    d = np.hypot(P[:, 0] - P[i, 0], P[:, 1] - P[i, 1])
    out = []
    for j in np.nonzero((d > 0.9) & (d < C.args.max_link))[0]:
        bearing = math.atan2(P[j, 1] - P[i, 1], P[j, 0] - P[i, 0])
        if abs((bearing - nodes[i][2] + math.pi) % (2 * math.pi) - math.pi) > math.radians(70):
            continue
        if abs((bearing - nodes[j][2] + math.pi) % (2 * math.pi) - math.pi) > math.radians(100):
            continue
        L, pts = dubins(nodes[i], nodes[j], C.args.radius)
        if pts is None or L > C.args.max_detour * d[j]:
            continue
        if C.path_ok(pts, from_start=(i == 0)):
            out.append((int(j), L, [(round(p[0], 3), round(p[1], 3)) for p in pts]))
    return i, out


def build_route(course, corner, args, log=print):
    C = Court(course, corner, args)
    cards = candidate_cards(course, C.W, C.H, C.outline)
    kind = np.array([k for *_, k in cards])
    carr = np.array([(x, y, f) for x, y, f, _ in cards])
    wt = np.array([{'piece': 2.0, 'wall': 1.0, 'floor': 1.0}[k] for k in kind])
    vps = []
    sp = args.grid
    for x in np.arange(0.9, C.W - 0.8, sp):
        for y in np.arange(0.6, C.H - 0.5, sp):
            if C.legal(x, y):
                vps += [(round(float(x), 2), round(float(y), 2), k * math.pi / 4) for k in range(8)]
    s = C.start
    # straight out of the start zone first (args.start_straight m), then the tour from there
    L0 = float(args.start_straight.get(corner, 0.0)) if isinstance(args.start_straight, dict) else 0.0
    q0 = (s.x + L0 * math.cos(s.yaw), s.y + L0 * math.sin(s.yaw), s.yaw)
    lead = [(round(s.x + d * math.cos(s.yaw), 3), round(s.y + d * math.sin(s.yaw), 3))
            for d in np.arange(0.1, L0 + 1e-9, 0.1)] if L0 > 0 else []
    if any(not C.legal(x, y, C.piece_grid) for x, y in lead):
        raise RuntimeError('%s: the straight %.1f m out of the start runs into a piece' % (corner, L0))
    C.nodes = [q0] + vps
    cov = [set(np.nonzero(readable(carr, C.polys, v))[0]) for v in C.nodes]
    with Pool(args.jobs, initializer=_init, initargs=(C,)) as pool:
        res = pool.map(_edges_from, range(len(C.nodes)), chunksize=50)
    E = {i: [(j, L) for j, L, _ in e] for i, e in res}
    EP = {(i, j): pts for i, e in res for j, L, pts in e}
    # keep the part of the graph the car can get anywhere in and back out of
    R = {i: [] for i in E}
    for u in E:
        for v, _ in E[u]:
            R[v].append(u)

    def reach(src, adj):
        seen, st = {src}, [src]
        while st:
            u = st.pop()
            for v in adj(u):
                if v not in seen:
                    seen.add(v)
                    st.append(v)
        return seen
    fw = reach(0, lambda u: [v for v, _ in E[u]])
    if len(fw) < 2:
        raise RuntimeError('%s: no legal way out of the start zone' % corner)
    # the largest strongly connected part the start can drive into
    core, left = set(), set(fw) - {0}
    while left and len(left) > len(core):
        n = max(left, key=lambda u: len(E[u]))
        comp = reach(n, lambda u: [v for v, _ in E[u] if v in fw]) & reach(n, lambda u: R[u])
        if len(comp) > len(core):
            core = comp
        left -= comp | {n}
    if not any(v in core for v, _ in E[0]):
        raise RuntimeError('%s: the start zone links to no part of the court the car can get back out of' % corner)
    E = dict((u, [(v, L) for v, L in E[u] if v in core]) for u in E)

    def dijkstra(src):
        dist, prev, pq = {src: 0.0}, {}, [(0.0, src)]
        while pq:
            dd, u = heapq.heappop(pq)
            if dd > dist[u]:
                continue
            for v, L in E[u]:
                if dd + L < dist.get(v, 1e9):
                    dist[v], prev[v] = dd + L, u
                    heapq.heappush(pq, (dd + L, v))
        return dist, prev
    reach_cov = set().union(*[cov[n] for n in core | {0}])
    cur, tour, covered, total = 0, [0], set(cov[0]), 0.0
    while total < args.budget:
        dist, prev = dijkstra(cur)
        best = None
        for v, dv in dist.items():
            if v == cur:
                continue
            path = [v]
            while path[-1] != cur:
                path.append(prev[path[-1]])
            gain = set().union(*[cov[n] for n in path]) - covered
            if not gain:
                continue
            sc = sum(wt[j] for j in gain) / (dv + 1.0)
            if best is None or sc > best[0]:
                best = (sc, v, dv, path[::-1], gain)
        if best is None or total + best[2] > args.budget:
            break
        _, v, dv, path, gain = best
        tour += path[1:]
        covered |= gain
        total += dv
        cur = v
        if covered >= reach_cov:
            break
    pts = [(s.x, s.y)] + lead
    for a, b in zip(tour[:-1], tour[1:]):
        pts += EP[(a, b)][1:]
    route = resample(pts, args.spacing)
    stats = dict((k, (int(sum(1 for j in covered if kind[j] == k)), int((kind == k).sum())))
                 for k in ('piece', 'wall', 'floor'))
    log('%s: %d viewpoints, %d links, %d in the core; tour %.0f m, %d points; cards readable: %s'
        % (corner, len(vps), sum(len(e) for e in E.values()), len(core), total, len(route),
           ', '.join('%s %d/%d' % (k, a, b) for k, (a, b) in stats.items())))
    return route, total, stats


def resample(pts, spacing):
    out = [pts[0]]
    acc = 0.0
    for a, b in zip(pts[:-1], pts[1:]):
        acc += math.hypot(b[0] - a[0], b[1] - a[1])
        if acc >= spacing:
            out.append(b)
            acc = 0.0
    if out[-1] != pts[-1]:
        out.append(pts[-1])
    return [(round(x, 2), round(y, 2)) for x, y in out[1:]]


def write_routes(path, routes, args):
    text = open(path).read()
    i = text.find(BEGIN)
    if i < 0:
        j = text.find('\nsearch_route')
        k = text.rfind('\n#', 0, j)     # take the comment block above the old route with it
        while k > 0 and text[text.rfind('\n', 0, k) + 1:k + 1].startswith('#'):
            k = text.rfind('\n', 0, k)
        i = (k + 1) if j >= 0 else len(text)
    lines = [BEGIN,
             '# One coverage route per start corner (arena frame, a point every ~%.2f m). Turn radius %.2f m,'
             % (args.spacing, args.radius),
             '# %.2f m from pieces, %.2f m from walls, %s. The mission drives'
             % (args.piece_clear, args.wall_clear, 'may cross the other corner zones' if getattr(args, 'zones_free', False)
                else '%.2f m outside the other corner zones' % args.zone_margin),
             '# the route of the corner the car starts in, then visits cards seen but not read.',
             'search_routes:']
    for corner, (route, total, stats) in routes.items():
        lines.append('  # %s: %.0f m; cards readable: %s' % (corner, total, ', '.join(
            '%s %d/%d' % (k, a, b) for k, (a, b) in stats.items())))
        lines.append('  %s: [' % corner + ', '.join('[%.2f, %.2f]' % p for p in route) + ']')
    open(path, 'w').write(text[:i].rstrip('\n') + '\n\n' + '\n'.join(lines) + '\n')


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--course', default=os.path.join(os.path.dirname(__file__), '..', 'config', 'course_squash.yaml'))
    ap.add_argument('--corner', default='all')
    ap.add_argument('--radius', type=float, default=1.3, help='turn radius the route is planned with (m)')
    ap.add_argument('--piece-clear', type=float, default=0.35)
    ap.add_argument('--wall-clear', type=float, default=0.45)
    ap.add_argument('--zone-margin', type=float, default=0.25)
    ap.add_argument('--zones-free', action='store_true', help='the route may cross the other corner zones')
    ap.add_argument('--start-piece-clear', type=float, default=0.25,
                    help='leaving the start zone: this close to pieces (car half-width 0.15 + 0.10 m)')
    ap.add_argument('--start-straight', default='',
                    help='drive straight out of the start first, per corner: "SE=0.8,NE=0.8" (m)')
    ap.add_argument('--overshoot', type=float, default=0.0,
                    help='on curves, the line this much wider (the car turning late) must be legal too (m)')
    ap.add_argument('--grid', type=float, default=0.35, help='viewpoint grid (m)')
    ap.add_argument("--max-link", type=float, default=3.5)
    ap.add_argument("--max-detour", type=float, default=2.0, help="a link may be this many times the straight distance")
    ap.add_argument('--budget', type=float, default=90.0, help='longest route (m)')
    ap.add_argument('--spacing', type=float, default=0.65)
    ap.add_argument('--jobs', type=int, default=os.cpu_count() or 1)
    ap.add_argument('--write', action='store_true', help='write the routes into the course file')
    ap.add_argument('--out', default='', help='write the routes into this copy of the course file instead')
    args = ap.parse_args()
    args.start_straight = dict((k.strip().upper(), float(v)) for k, v in
                               (kv.split('=') for kv in args.start_straight.split(',') if kv.strip()))
    course = load_course(args.course)
    corners = CORNERS if args.corner == 'all' else [args.corner.upper()]
    routes = dict((k, build_route(course, k, args)) for k in corners)
    if args.write or args.out:
        path = args.out or args.course
        if args.out:
            open(path, 'w').write(open(args.course).read())
        write_routes(path, routes, args)
        print('written to %s' % path)


if __name__ == '__main__':
    main()
