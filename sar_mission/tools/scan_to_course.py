#!/usr/bin/env python3
"""Phone/iPad scan of the squash court (Modelar etc., PLY) -> course file + preview, no clicking.

    python3 tools/scan_to_course.py "Scan 1.ply" --out config/course_squash.yaml --preview scan.png

What it does (1 Dec scan: 35 M points, ~2 min on a laptop, ~1 GB RAM):
 1. reads the PLY in chunks and averages it into 3 cm cells (a 700 MB scan becomes ~0.5 M points);
 2. finds the floor (up axis = y for ARKit apps like Modelar; --up z for others);
 3. squares the court: the angle where the walls line up best, then the inner wall faces on each side.
    The court is centred between them with the official size (--court 9.72 6.38);
 4. names the corners by the coloured zone tape on the floor (red / yellow / green / blue), with the
    corner --sw-colour as SW (arena origin, x along the long wall). Only two of the four corners can
    be SW in a right-handed frame; if the colour you ask for isn't one of them, the scan is probably
    mirrored: try --mirror and CHECK ON THE COURT (back to the glass wall: which colour is back right?);
 5. finds the fixed obstacles (anything 5-80 cm above the floor inside the court): box or cone, centre,
    size, yaw, height;
 6. writes the course file (corner_colours, exits, start_positions, obstacles) and a top-view preview.
    Look at the preview: every piece should have a box drawn on it and nothing else should.

Then use it on the car: course_file:=<file> (default config/course_squash.yaml) and prior_map:=course.
"""
import argparse
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

PLY_TYPES = {'char': 'i1', 'int8': 'i1', 'uchar': 'u1', 'uint8': 'u1', 'short': 'i2', 'int16': 'i2',
             'ushort': 'u2', 'uint16': 'u2', 'int': 'i4', 'int32': 'i4', 'uint': 'u4', 'uint32': 'u4',
             'float': 'f4', 'float32': 'f4', 'double': 'f8', 'float64': 'f8'}
CORNERS = ('SW', 'SE', 'NE', 'NW')


# ------------------------------------------------------------------------------ reading -----
def read_voxels(path, cell=0.03, chunk=2000000):
    """Binary PLY with x y z (+ red green blue) -> (N, 6) cell means: x, y, z, r, g, b."""
    with open(path, 'rb') as f:
        head = b''
        while not head.endswith(b'end_header\n'):
            line = f.readline()
            if not line:
                raise ValueError('%s: no end_header' % path)
            head += line
        off = len(head)
    lines = head.decode('ascii', 'replace').splitlines()
    fmt = [l.split()[1] for l in lines if l.startswith('format')][0]
    if fmt == 'ascii':
        raise ValueError('ASCII PLY: export binary from the app (or convert with CloudCompare)')
    end = '<' if fmt == 'binary_little_endian' else '>'
    props, n, in_vertex = [], 0, False
    for l in lines:
        p = l.split()
        if p[:2] == ['element', 'vertex']:
            n, in_vertex = int(p[2]), True
        elif p and p[0] == 'element':
            in_vertex = False
        elif in_vertex and p and p[0] == 'property':
            props.append((p[2], end + PLY_TYPES[p[1]]))
    dt = np.dtype(props)
    m = np.memmap(path, dtype=dt, mode='r', offset=off, shape=(n,))
    has_rgb = all(k in dt.names for k in ('red', 'green', 'blue'))
    keys, sums = [], []

    def merge(keys, sums):
        k = np.concatenate(keys)
        s = np.concatenate(sums)
        u, inv = np.unique(k, return_inverse=True)
        out = np.zeros((len(u), s.shape[1]))
        np.add.at(out, inv, s)
        return [u], [out]

    for i in range(0, n, chunk):
        c = m[i:i + chunk]
        xyz = np.stack([c['x'], c['y'], c['z']], 1).astype(np.float64)
        rgb = (np.stack([c['red'], c['green'], c['blue']], 1).astype(np.float64) if has_rgb
               else np.full((len(c), 3), 128.0))
        ok = np.isfinite(xyz).all(1)
        xyz, rgb = xyz[ok], rgb[ok]
        q = np.floor(xyz / cell).astype(np.int64) + (1 << 20)
        k = (q[:, 0] << 42) + (q[:, 1] << 21) + q[:, 2]
        u, inv, cnt = np.unique(k, return_inverse=True, return_counts=True)
        s = np.zeros((len(u), 7))
        np.add.at(s, inv, np.hstack([xyz, rgb, np.ones((len(xyz), 1))]))
        keys.append(u)
        sums.append(s)
        if len(keys) > 4:
            keys, sums = merge(keys, sums)
    keys, sums = merge(keys, sums)
    s = sums[0]
    return s[:, :6] / s[:, 6:7], s[:, 6]


# ------------------------------------------------------------------------------ court -------
def peak_near(values, target, window=0.45, step=0.02):
    """Wall face: the strongest 2 cm bin of `values` within `window` of target."""
    e = np.arange(target - window, target + window + step, step)
    h, _ = np.histogram(values, bins=e)
    if h.max() == 0:
        return target
    return float(e[np.argmax(h)] + step / 2)


def square_court(xy, h, court):
    """(angle, centre) that put the court axis-aligned and centred; xy floor-plane points, h heights."""
    import cv2
    floor = np.abs(h) < 0.04
    (cx, cy), (w, l), ang = cv2.minAreaRect(xy[floor].astype(np.float32))
    wall = (h > 0.3) & (h < 1.6)
    W = xy[wall]
    best = None
    for a in np.arange(ang - 4.0, ang + 4.0, 0.05):
        t = math.radians(a)
        R = np.array([[math.cos(t), math.sin(t)], [-math.sin(t), math.cos(t)]])
        q = (W - [cx, cy]) @ R.T
        sc = 0
        for k in (0, 1):
            hh, _ = np.histogram(q[:, k], bins=np.arange(-8, 8, 0.02))
            sc += np.sort(hh)[-4:].sum()
        if best is None or sc > best[0]:
            best = (sc, a)
    a = best[1]
    t = math.radians(a)
    R = np.array([[math.cos(t), math.sin(t)], [-math.sin(t), math.cos(t)]])
    q = (W - [cx, cy]) @ R.T
    qf = (xy[floor] - [cx, cy]) @ R.T
    long_axis = 0 if np.ptp(qf[:, 0]) >= np.ptp(qf[:, 1]) else 1
    faces = []
    for k in (0, 1):
        lo, hi = np.percentile(qf[:, k], [0.5, 99.5])
        faces.append((peak_near(q[:, k], lo), peak_near(q[:, k], hi)))
    mid = np.array([(faces[0][0] + faces[0][1]) / 2, (faces[1][0] + faces[1][1]) / 2])
    size = (faces[0][1] - faces[0][0], faces[1][1] - faces[1][0])
    centre = np.array([cx, cy]) + mid @ R          # back to scan coordinates
    if long_axis == 1:
        a += 90.0
        size = (size[1], size[0])
    return math.radians(a), centre, size


def to_court(xy, angle, centre, court, flip=False, mirror=False):
    t = angle
    R = np.array([[math.cos(t), math.sin(t)], [-math.sin(t), math.cos(t)]])
    q = (xy - centre) @ R.T
    if mirror:
        q[:, 1] = -q[:, 1]
    if flip:
        q = -q
    return q + [court[0] / 2.0, court[1] / 2.0]


def colour_name(rgb):
    """Zone tape colour from the mean RGB of its saturated floor cells, or None."""
    import cv2
    px = np.clip(rgb, 0, 255).astype(np.uint8)[None, :, ::-1]
    hsv = cv2.cvtColor(px, cv2.COLOR_BGR2HSV)[0].astype(float)
    sat = (hsv[:, 1] > 90) & (hsv[:, 2] > 50)
    if sat.sum() < 30:
        return None
    hue = hsv[sat, 0]
    votes = {'red': np.sum((hue < 9) | (hue > 170)), 'yellow': np.sum((hue > 18) & (hue < 38)),
             'green': np.sum((hue > 45) & (hue < 95)), 'blue': np.sum((hue > 98) & (hue < 130))}
    c = max(votes, key=votes.get)
    return c if votes[c] >= 20 else None


def corner_colours(q, h, rgb, court, size=1.5):
    sx, sy = court
    fl = np.abs(h) < 0.04
    spots = {'SW': (0, 0), 'SE': (sx - size, 0), 'NE': (sx - size, sy - size), 'NW': (0, sy - size)}
    out = {}
    for c, (x0, y0) in spots.items():
        m = fl & (q[:, 0] > x0) & (q[:, 0] < x0 + size) & (q[:, 1] > y0) & (q[:, 1] < y0 + size)
        out[c] = colour_name(rgb[m])
    return out


# ------------------------------------------------------------------------------ obstacles ---
def find_obstacles(q, h, rgb, court, res=0.05, margin=0.15, min_cells=6):
    import cv2
    sx, sy = court
    inside = (q[:, 0] > margin) & (q[:, 0] < sx - margin) & (q[:, 1] > margin) & (q[:, 1] < sy - margin)
    m = inside & (h > 0.05) & (h < 0.8)
    W, H = int(sx / res) + 1, int(sy / res) + 1
    g = np.zeros((H, W))
    np.add.at(g, ((q[m, 1] / res).astype(int), (q[m, 0] / res).astype(int)), 1)
    occ = (g >= 3).astype(np.uint8)
    occ = cv2.morphologyEx(occ, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    occ = cv2.morphologyEx(occ, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    k, cc, st, _ = cv2.connectedComponentsWithStats(occ)
    out = []
    for i in range(1, k):
        if st[i, 4] < min_cells:
            continue
        ys, xs = np.where(cc == i)
        x0, x1, y0, y1 = xs.min() * res, (xs.max() + 1) * res, ys.min() * res, (ys.max() + 1) * res
        if (x1 - x0) < 0.12 and (y1 - y0) < 0.12:
            continue
        sel = inside & (q[:, 0] > x0) & (q[:, 0] < x1) & (q[:, 1] > y0) & (q[:, 1] < y1) & (h > 0.03) & (h < 0.9)
        if sel.sum() < 30:
            continue
        hmax = float(np.percentile(h[sel], 95))
        top = sel & (h > min(0.25, 0.5 * hmax))
        P = q[top] if top.sum() > 30 else q[sel]
        mu = np.median(P, 0)
        C = np.cov((P - mu).T)
        w, v = np.linalg.eigh(C)
        a = math.atan2(v[1, 1], v[0, 1])
        R = np.array([[math.cos(a), math.sin(a)], [-math.sin(a), math.cos(a)]])
        r = (P - mu) @ R.T
        lo, hi = np.percentile(r, 3, 0), np.percentile(r, 97, 0)
        c = mu + ((lo + hi) / 2) @ R
        dims = hi - lo
        wall_gap = min(x0, y0, sx - x1, sy - y1)
        if min(dims) < 0.08:
            continue                                  # a sliver: the scan's doubled wall
        if wall_gap < 0.4 and (max(dims) < 0.3 or max(dims) > 4 * min(dims)):
            continue                                  # small bit or long strip hugging a wall
        red = colour_name(rgb[sel]) == 'red'
        if red and max(dims) < 0.6 and hmax > 0.4:
            m2 = sel & (h > 0.6 * hmax)          # cone: its tip is its centre
            cxy = q[m2].mean(0) if m2.sum() > 5 else c
            out.append({'type': 'cone', 'x': float(cxy[0]), 'y': float(cxy[1]), 'sx': 0.35, 'sy': 0.35,
                        'h': hmax, 'yaw': 0.0})
        else:
            yaw = (math.degrees(a) + 90.0) % 180.0 - 90.0
            out.append({'type': 'box', 'x': float(c[0]), 'y': float(c[1]), 'sx': float(dims[0]),
                        'sy': float(dims[1]), 'h': hmax, 'yaw': yaw})
    return out


# ------------------------------------------------------------------------------ output ------
def write_course(path, court, colours, obstacles, measured, source):
    sx, sy = court
    z = 0.75
    L = ['# The squash court from the scan %s (tools/scan_to_course.py), arena frame.' % os.path.basename(source),
         '# Use: course_file:=<this file>, and prior_map:=course for known-map mode (KNOWN_MAP.md).',
         '# Arena frame: origin = the corner called SW, x along the LONG wall towards SE, y towards NW, metres.',
         '# CHECK ON THE DAY: back to the glass wall, facing the front wall: which colour is back right?',
         'arena_size: [%.2f, %.2f]          # the scan measured %.2f x %.2f wall to wall' % (sx, sy, measured[0], measured[1]),
         'corners_photo: ""',
         'corner_colours: {%s}' % ', '.join('%s: %s' % (c, colours.get(c) or 'unknown') for c in CORNERS),
         'start_positions:                  # car centre on each start mark, facing along the long wall',
         '  SW: {x: %.2f, y: %.2f, heading: 0}' % (z, z),
         '  SE: {x: %.2f, y: %.2f, heading: 180}' % (sx - z, z),
         '  NE: {x: %.2f, y: %.2f, heading: 180}' % (sx - z, sy - z),
         '  NW: {x: %.2f, y: %.2f, heading: 0}' % (z, sy - z),
         'exits:                            # zone centres with their tape colour (1.5 x 1.5 m corner zones)']
    pos = {'SW': (z, z), 'SE': (sx - z, z), 'NE': (sx - z, sy - z), 'NW': (z, sy - z)}
    for c in CORNERS:
        if colours.get(c):
            L.append('  - {colour: %s, x: %.2f, y: %.2f, size_x: 1.5, size_y: 1.5}' % (colours[c], pos[c][0], pos[c][1]))
    L.append('# Fixed obstacles (sizes include the scan blur). yaw in degrees.')
    L.append('obstacles:')
    for o in obstacles:
        if o['type'] == 'cone':
            L.append('  - {type: cone, x: %.2f, y: %.2f, sx: 0.35, sy: 0.35, h: %.2f}' % (o['x'], o['y'], o['h']))
        else:
            L.append('  - {type: box,  x: %.2f, y: %.2f, yaw: %.0f, sx: %.2f, sy: %.2f, h: %.2f}'
                     % (o['x'], o['y'], o['yaw'], o['sx'], o['sy'], o['h']))
    L.append('check_points: []')
    with open(path, 'w') as f:
        f.write('\n'.join(L) + '\n')


def preview(path, q, h, rgb, court, obstacles, colours):
    import cv2
    res, pad = 0.02, 0.2
    sx, sy = court
    W, H = int((sx + 2 * pad) / res), int((sy + 2 * pad) / res)
    img = np.zeros((H, W, 3), np.uint8)

    def px(x, y):
        return int((x + pad) / res), H - 1 - int((y + pad) / res)
    fl = np.abs(h) < 0.03
    c = ((q[fl, 0] + pad) / res).astype(int)
    r = H - 1 - ((q[fl, 1] + pad) / res).astype(int)
    ok = (c >= 0) & (c < W) & (r >= 0) & (r < H)
    img[r[ok], c[ok]] = (rgb[fl][ok][:, ::-1] * 0.6).astype(np.uint8)
    m = (h > 0.05) & (h < 0.8)
    c = ((q[m, 0] + pad) / res).astype(int)
    r = H - 1 - ((q[m, 1] + pad) / res).astype(int)
    ok = (c >= 0) & (c < W) & (r >= 0) & (r < H)
    img[r[ok], c[ok]] = (255, 0, 255)
    cv2.rectangle(img, px(0, sy), px(sx, 0), (0, 255, 0), 1)
    for i, o in enumerate(obstacles):
        if o['type'] == 'cone':
            cv2.circle(img, px(o['x'], o['y']), int(0.175 / res), (0, 255, 255), 2)
        else:
            box = cv2.boxPoints(((px(o['x'], o['y'])), (o['sx'] / res, o['sy'] / res), -o['yaw']))
            cv2.polylines(img, [box.astype(np.int32)], True, (0, 255, 255), 2)
        cv2.putText(img, str(i + 1), px(o['x'] + 0.2, o['y'] + 0.2), 0, 0.5, (255, 255, 255), 1)
    for cn, (x, y) in {'SW': (0.1, 0.1), 'SE': (sx - 1.0, 0.1), 'NE': (sx - 1.0, sy - 0.3), 'NW': (0.1, sy - 0.3)}.items():
        cv2.putText(img, '%s %s' % (cn, colours.get(cn) or '?'), px(x, y), 0, 0.6, (255, 255, 255), 2)
    cv2.imwrite(path, img)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('ply')
    ap.add_argument('--out', default='course_scan.yaml')
    ap.add_argument('--preview', default='')
    ap.add_argument('--court', type=float, nargs=2, default=[9.72, 6.38], help='official inner size, long side first')
    ap.add_argument('--sw-colour', default='yellow', help='zone colour of the corner called SW')
    ap.add_argument('--mirror', action='store_true', help='the scan is a mirror image (check on the court!)')
    ap.add_argument('--up', default='y', choices=['x', 'y', 'z'], help='up axis in the file (Modelar/ARKit: y)')
    ap.add_argument('--cell', type=float, default=0.03)
    args = ap.parse_args()

    pts, _ = read_voxels(args.ply, args.cell)
    print('%d cells' % len(pts))
    up = 'xyz'.index(args.up)
    plane = [i for i in range(3) if i != up]
    hgt = pts[:, up]
    hist, e = np.histogram(hgt, bins=np.arange(hgt.min(), hgt.max() + 0.02, 0.02))
    floor = e[np.argmax(hist)] + 0.01
    sel = np.abs(hgt - floor) < 0.05
    floor = float(np.median(hgt[sel]))
    h = hgt - floor
    # top view as a right-handed (east, north) frame: for y-up files that is (x, -z)
    xy = np.stack([pts[:, plane[0]], -pts[:, plane[1]] if args.up == 'y' else pts[:, plane[1]]], 1)
    rgb = pts[:, 3:6]
    angle, centre, measured = square_court(xy, h, args.court)
    print('court measured %.2f x %.2f m wall to wall (official %.2f x %.2f)' % (measured + tuple(args.court)))
    found = None
    for flip in (False, True):
        q = to_court(xy, angle, centre, args.court, flip=flip, mirror=args.mirror)
        cols = corner_colours(q, h, rgb, args.court)
        if cols.get('SW') == args.sw_colour.lower():
            found = (q, cols)
            break
    if found is None:
        q = to_court(xy, angle, centre, args.court, mirror=args.mirror)
        cols = corner_colours(q, h, rgb, args.court)
        print('WARNING: %s is not a possible SW corner (corners: %s). The scan may be mirrored (--mirror), '
              'or the tape was not seen. Keeping the first orientation.' % (args.sw_colour, cols))
        found = (q, cols)
    q, cols = found
    print('corner colours: %s' % cols)
    obs = find_obstacles(q, h, rgb, args.court)
    for i, o in enumerate(obs):
        print('%2d %-4s x %.2f y %.2f  %.2f x %.2f m  h %.2f  yaw %.0f' % (i + 1, o['type'], o['x'], o['y'], o['sx'],
                                                                         o['sy'], o['h'], o['yaw']))
    write_course(args.out, tuple(args.court), cols, obs, measured, args.ply)
    print('wrote %s' % args.out)
    if args.preview:
        preview(args.preview, q, h, rgb, tuple(args.court), obs, cols)
        print('preview %s' % args.preview)


if __name__ == '__main__':
    main()
