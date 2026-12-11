#!/usr/bin/env python3
"""After a run: rebuild the answer file from what the car recorded, with hindsight. Laptop or car, no ROS.

    python3 tools/answer_redo.py <run folder> [<bag folder>]

    python3 tools/answer_redo.py latest                      # the newest mission run, its bag found
    python3 tools/answer_redo.py latest --use snap80         # hand in another file than answer_hybrid

<run folder>: ~/run_logs/mission_<MMDD_HHMMSS>  (sar_run/ and settings/ inside), or "latest"
<bag folder>: ~/bags/mission_<MMDD_HHMMSS>      (found by name when left out; without a bag only the
                                                 "snap" files are made)

Never touches the car's own sar_run/answer.csv. Writes new files to <run folder>/sar_run/redo/:

  answer_car.csv       a copy of the car's file, for reference
  answer_snapNN.csv    the car's answer lines, positions from tracks.csv snapped onto the pieces up to
                       NN cm (50 / 80 / 120). 80 is what the car does, minus the card's facing.
  answer_rays.csv      every card read followed along the camera's line of sight to the first box,
                       cone or wall it hits: the card goes there (11 Dec: cards stand at walls too). Reads of one face are voted into one
                       line. Lines the rays could not place are filled in from the car's file.
  answer_hybrid.csv    the car's own lines and classes, each moved onto the rays' face for the same
                       class within 1 m (each rays line used once). Never adds or drops a line.
                       Simulated with 11 cards (redo/synth): as good as the car's file with no drift,
                       better with 0.4-0.9 m of drift (cards within 30 cm: 9.4 vs 7.2 at 0.4 m).

The chosen file (answer_hybrid.csv, or --use car / snap50 / snap80 / snap120 / rays) is checked (at most
12 lines, known classes, on the court) and copied to <run folder>/ANSWER_TO_HAND_IN.csv and
~/ANSWER_TO_HAND_IN.csv.

The 11 Dec court slot (cards at known places, tools/slot_review.py) checks which file is best.
Takes a few seconds.
"""
import csv
import json
import math
import os
import shutil
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..'))
from bagread import Bag  # noqa: E402
from sar_mission.core.answer_fix import clamp_to_court, snap_to_piece  # noqa: E402
from sar_mission.core.course import corner_for, load_course  # noqa: E402
from sar_mission.core.geometry import ArenaFrame  # noqa: E402

CLASSES = ('SAFE', 'INJURED', 'HOSTAGE', 'THREAT')
FX, CX = 265.0, 320.0        # detector frames 640 x 360 (checked on 10 Dec: bearings agree with tracks to ~1 deg)
CARD_FH = 140.0              # bbox height (px) x range (m), median of 10 Dec reads (spread about x2)
MAX_RANGE = 4.5
MIN_P = 0.6                  # a read counts if its best class has at least this probability
WALL_CARDS = True            # 11 Dec video: cards also stand at the walls, not only on the pieces
MERGE_SAME = 0.6             # rays line and car line of the same class this close = the same card
HYBRID_MOVE = 1.0            # hybrid: a car line moves onto a rays line of its class this close (m)


# ---- inputs ------------------------------------------------------------------------------------
def settings(run):
    p = os.path.join(run, 'settings', 'launch_args.txt')
    out = {}
    if os.path.exists(p):
        for line in open(p):
            if ': ' in line:
                k, v = line.split(': ', 1)
                out[k.strip()] = v.strip()
    return out


def course_file(run):
    p = os.path.join(run, 'settings', 'course_squash.yaml')       # the copy saved with the run
    return p if os.path.exists(p) else os.path.join(HERE, '..', 'config', 'course_squash.yaml')


def read_answer(path):
    rows = []
    for line in open(path):
        parts = [s.strip() for s in line.split(',')]
        if len(parts) == 3 and parts[0].upper() in CLASSES:
            rows.append((parts[0].upper(), float(parts[1]), float(parts[2])))
    return rows


def clamp_rows(rows, size, margin=2.0):
    """Lines pulled onto the court (judges' cm): only positions on the court can score (the car does this
    too since 10 Dec, answer_clamp)."""
    X, Y = size[1] * 100.0, size[0] * 100.0
    return [(c, min(max(x, margin), X - margin), min(max(y, margin), Y - margin)) for c, x, y in rows]


def write_answer(path, rows):
    with open(path + '.tmp', 'w') as f:
        for cls, x, y in rows[:12]:
            f.write('%s, %d, %d\n' % (cls, int(round(x)), int(round(y))))
    os.replace(path + '.tmp', path)


def judges(ax, ay, size):
    """arena (m) -> judges' frame (cm): origin at the red corner, x along the short walls."""
    return (size[1] - ay) * 100.0, ax * 100.0


def arena_xy(jx, jy, size):
    return jy / 100.0, size[1] - jx / 100.0


# ---- the snap files ------------------------------------------------------------------------------
def snap_files(run, out, course, size):
    d = os.path.join(run, 'sar_run')
    mt = json.load(open(os.path.join(d, 'map_targets.json')))
    tracks = dict((int(r['id']), r) for r in csv.DictReader(open(os.path.join(d, 'tracks.csv'))))
    made = []
    for cm in (50, 80, 120):
        rows = []
        for e in mt.get('targets') or []:
            r = tracks.get(int(e.get('id', -1)))
            if r is None:                                  # no track: keep the car's line as it is
                rows.append((e['class'].upper(), e['x'] * 100.0, e['y'] * 100.0))
                continue
            ax, ay = float(r['arena_x_m']), float(r['arena_y_m'])
            (ax, ay), _ = snap_to_piece(ax, ay, course['obstacles'], cm / 100.0)
            ax, ay = clamp_to_court(ax, ay, size[0], size[1])
            rows.append((e['class'].upper(),) + judges(ax, ay, size))
        p = os.path.join(out, 'answer_snap%d.csv' % cm)
        write_answer(p, rows)
        made.append(p)
    return made


# ---- the rays file -------------------------------------------------------------------------------
def piece_faces(piece):
    """Outline segments of a piece (arena frame): a box's 4 sides; a cone as 8 sides of its circle."""
    px, py = float(piece['x']), float(piece['y'])
    if piece.get('type') == 'cone':
        r = 0.5 * float(piece['sx'])
        pts = [(px + r * math.cos(k * math.pi / 4 + math.pi / 8), py + r * math.sin(k * math.pi / 4 + math.pi / 8))
               for k in range(8)]
    else:
        c, s = math.cos(piece.get('yaw', 0.0)), math.sin(piece.get('yaw', 0.0))
        hx, hy = 0.5 * float(piece['sx']), 0.5 * float(piece['sy'])
        pts = [(px + c * lx - s * ly, py + s * lx + c * ly) for lx, ly in ((hx, -hy), (hx, hy), (-hx, hy), (-hx, -hy))]
    return [(pts[k], pts[(k + 1) % len(pts)]) for k in range(len(pts))]


def ray_hit(ox, oy, yaw, segs):
    """First segment hit by the ray from (ox, oy) along yaw: (distance, segment key, point) or None."""
    dx, dy = math.cos(yaw), math.sin(yaw)
    best = None
    for key, (a, b) in segs:
        ex, ey = b[0] - a[0], b[1] - a[1]
        den = dx * ey - dy * ex
        if abs(den) < 1e-9:
            continue
        t = ((a[0] - ox) * ey - (a[1] - oy) * ex) / den
        u = ((a[0] - ox) * dy - (a[1] - oy) * dx) / den
        if t > 0.05 and -1e-6 <= u <= 1 + 1e-6 and (best is None or t < best[0]):
            best = (t, key, (ox + t * dx, oy + t * dy))
    return best


def card_reads(bag):
    """(stamp, bbox, probs) of every classified card read in the run."""
    out = []
    for _, m in bag.read('/sar/detections'):
        try:
            d = json.loads(m.data)
        except ValueError:
            continue
        if not str(d.get('frame', '')).startswith('zed'):
            continue
        for it in d.get('items', []):
            if it.get('kind') == 'board' and it.get('probs') and it.get('bbox'):
                pr = dict((k.upper(), float(v)) for k, v in it['probs'].items())
                # the camera's time when the bag has it (11 Dec on); before, the processing time (the
                # frame was 3-7 s older than that: rays from older bags use a pose from after the frame)
                out.append((float(d.get('image_stamp') or d['stamp']), it['bbox'], pr))
    return out


def rays_lines(bag, arena, course, size, log):
    od = np.array([(m.stamp, m.x, m.y, m.yaw) for _, m in bag.read('/sar/odom')])
    if not len(od):
        log('   no /sar/odom in the bag: no rays file')
        return None
    return place_reads(card_reads(bag), od, arena, course, size, log)


def place_reads(reads, od, arena, course, size, log=print):
    """reads: [(stamp, bbox, probs)]; od: array of (stamp, x, y, yaw), the car's pose in the start frame.
    -> answer lines [{'cls', 'w', 'n', 'piece', 'xy' (judges cm)}], most votes first."""
    segs = []
    for i, p in enumerate(course['obstacles']):
        for j, sg in enumerate(piece_faces(p)):
            segs.append(((i, j), sg))
    W, H = size
    walls = [((0, 0), (W, 0)), ((W, 0), (W, H)), ((W, H), (0, H)), ((0, H), (0, 0))]
    segs += [(('wall', k), sg) for k, sg in enumerate(walls)]
    faces = {}
    n = dict(reads=0, weak=0, wall=0, none=0, range=0, used=0)
    for stamp, bb, probs in reads:
        n['reads'] += 1
        cls = max(CLASSES, key=lambda c: probs.get(c, 0.0))
        if probs.get(cls, 0.0) < MIN_P:
            n['weak'] += 1
            continue
        i = int(np.clip(np.searchsorted(od[:, 0], stamp), 1, len(od) - 1))
        p0, p1 = od[i - 1], od[i]
        f = 0.0 if p1[0] == p0[0] else min(max((stamp - p0[0]) / (p1[0] - p0[0]), 0.0), 1.0)
        x, y = p0[1] + f * (p1[1] - p0[1]), p0[2] + f * (p1[2] - p0[2])
        yaw = p0[3] + f * math.atan2(math.sin(p1[3] - p0[3]), math.cos(p1[3] - p0[3]))
        u = 0.5 * (bb[0] + bb[2])
        ax, ay = arena.to_arena(x, y)
        ayaw = arena.yaw_to_arena(yaw + math.atan2(CX - u, FX))
        hit = ray_hit(ax, ay, ayaw, segs)
        if hit is None or hit[0] > MAX_RANGE:
            n['none'] += 1
            continue
        if hit[1][0] == 'wall' and not WALL_CARDS:
            n['wall'] += 1
            continue
        est = CARD_FH / max(bb[3] - bb[1], 1.0)
        if not 0.45 * est <= hit[0] <= 2.2 * est:          # the box size says it is much nearer / further
            n['range'] += 1
            continue
        n['used'] += 1
        key = hit[1]
        if key[0] == 'wall':                 # a card standing at a wall: grouped per 0.6 m along that wall
            along = hit[2][0] if key[1] in (0, 2) else hit[2][1]
            key = ('wall', key[1], int(along // 0.6))
            n['wall'] += 1
            fc = faces.setdefault(key, {'votes': dict((c, 0.0) for c in CLASSES), 'pts': []})
            for c in CLASSES:
                fc['votes'][c] += probs.get(c, 0.0)
            fc['pts'].append(hit[2])
            continue
        pc = course['obstacles'][key[0]]
        if pc.get('type') == 'cone':          # a cone's 8 sides -> its 4 sides N / E / S / W
            out_a = math.atan2(hit[2][1] - float(pc['y']), hit[2][0] - float(pc['x']))
            key = (key[0], int(round(out_a / (math.pi / 2))) % 4)
        fc = faces.setdefault(key, {'votes': dict((c, 0.0) for c in CLASSES), 'pts': []})
        for c in CLASSES:
            fc['votes'][c] += probs.get(c, 0.0)
        fc['pts'].append(hit[2])
    log('   rays: %(reads)d card reads, %(used)d placed (%(wall)d of them at a wall); skipped: %(weak)d unsure, '
        '%(none)d hit nothing, %(range)d range disagrees with the box size' % n)
    lines = []
    for key, fc in faces.items():
        cls = max(CLASSES, key=lambda c: fc['votes'][c])
        mx = float(np.mean([q[0] for q in fc['pts']]))
        my = float(np.mean([q[1] for q in fc['pts']]))
        if key[0] == 'wall':
            piece = 'W%d' % key[1]
        else:
            (mx, my), _ = snap_to_piece(mx, my, [course['obstacles'][key[0]]], 1.0)   # back onto the outline
            piece = key[0] + 1
        lines.append({'cls': cls, 'w': fc['votes'][cls], 'n': len(fc['pts']), 'piece': piece,
                      'xy': judges(mx, my, size)})
    # one card read across a corner of a piece: the same class on the same piece, this close = one line
    lines.sort(key=lambda l: -l['w'])
    kept = []
    for l in lines:
        twin = next((k for k in kept if k['cls'] == l['cls'] and k['piece'] == l['piece'] and
                     math.hypot(k['xy'][0] - l['xy'][0], k['xy'][1] - l['xy'][1]) < 40.0), None)
        if twin is None:
            kept.append(l)
        else:
            twin['w'] += l['w']
            twin['n'] += l['n']
    kept.sort(key=lambda l: -l['w'])
    return kept


def hybrid(car, lines):
    """The car's lines, each moved onto the nearest unused rays line of the same class within HYBRID_MOVE."""
    out, used = [], set()
    for cls, x, y in car:
        best = None
        for i, l in enumerate(lines):
            if i in used or l['cls'] != cls:
                continue
            d = math.hypot(l['xy'][0] - x, l['xy'][1] - y)
            if d < HYBRID_MOVE * 100.0 and (best is None or d < best[0]):
                best = (d, i)
        if best is None:
            out.append((cls, x, y))
        else:
            used.add(best[1])
            out.append((cls,) + tuple(lines[best[1]]['xy']))
    return out


def check(rows, size):
    """Problems with an answer file: [text]. Judges' frame: x 0..short wall, y 0..long wall, in cm."""
    bad = []
    if not rows:
        bad.append('no lines')
    if len(rows) > 12:
        bad.append('%d lines (at most 12 count)' % len(rows))
    for cls, x, y in rows:
        if cls not in CLASSES:
            bad.append('class %s' % cls)
        if not (0 <= x <= size[1] * 100.0 and 0 <= y <= size[0] * 100.0):
            bad.append('%s at (%d, %d) is off the court' % (cls, x, y))
    return bad


def find_latest(base='~/run_logs'):
    base = os.path.expanduser(base)
    runs = sorted(d for d in os.listdir(base) if d.startswith('mission_') and os.path.isdir(os.path.join(base, d)))
    if not runs:
        sys.exit('no mission_* folder in %s' % base)
    return os.path.join(base, runs[-1])


def main(run, bag_dir=None, use='hybrid'):
    run = find_latest() if run == 'latest' else os.path.expanduser(run.rstrip('/'))
    if bag_dir is None:
        guess = os.path.expanduser(os.path.join('~/bags', os.path.basename(run)))
        if os.path.isdir(guess):
            bag_dir = guess
    sr = os.path.join(run, 'sar_run')
    out = os.path.join(sr, 'redo')
    os.makedirs(out, exist_ok=True)
    report = []

    def log(s):
        print(s)
        report.append(s)

    course = load_course(course_file(run))
    size = tuple(course['arena_size'])
    car_path = os.path.join(sr, 'answer.csv')
    car = read_answer(car_path) if os.path.exists(car_path) else []
    if os.path.exists(car_path):
        shutil.copyfile(car_path, os.path.join(out, 'answer_car.csv'))
    log('== %s: the car answered %d lines' % (os.path.basename(run), len(car)))
    made = snap_files(run, out, course, size)
    log('   made %s' % ', '.join(os.path.basename(p) for p in made))

    if bag_dir:
        corner = corner_for(settings(run).get('start_corner', 'SW'), course)
        arena = ArenaFrame(course['starts'][corner], course['arena_size'], zone=course['zone_size'])
        lines = rays_lines(Bag(os.path.expanduser(bag_dir)), arena, course, size, log)
        if lines is not None:
            rows, used_car = [], set()
            for l in lines:
                rows.append((l['cls'],) + l['xy'])
                for k, c in enumerate(car):     # the car's line for the same card is replaced
                    if k not in used_car and c[0] == l['cls'] and \
                            math.hypot(c[1] - l['xy'][0], c[2] - l['xy'][1]) < MERGE_SAME * 100.0:
                        used_car.add(k)
                        break
            n_rays = len(rows)
            target = max(len(car), n_rays)
            for k, c in enumerate(car):
                if len(rows) >= min(target, 12):
                    break
                if k not in used_car:
                    rows.append(c)
            p = os.path.join(out, 'answer_rays.csv')
            write_answer(p, clamp_rows(rows, size))
            log('   made answer_rays.csv: %d lines from the rays, %d filled in from the car\'s file'
                % (min(n_rays, 12), max(0, min(len(rows), 12) - n_rays)))
            hy = hybrid(car, lines)
            write_answer(os.path.join(out, 'answer_hybrid.csv'), clamp_rows(hy, size))
            moved = sum(1 for a, b in zip(car, hy) if (a[1], a[2]) != (b[1], b[2]))
            log('   made answer_hybrid.csv: the car\'s %d lines, %d moved onto a face the rays found' % (len(car), moved))
            log('\n   rays lines (votes, reads, piece):')
            for l in lines[:12]:
                log('     %-8s %4.0f, %4.0f   %.1f  %d  #%s' % (l['cls'], l['xy'][0], l['xy'][1], l['w'], l['n'],
                                                               l['piece']))
    else:
        log('   no bag found (~/bags/%s): no rays / hybrid files' % os.path.basename(run))
    log('\n   files in %s (the car\'s answer.csv is unchanged)' % out)
    pick = os.path.join(out, 'answer_%s.csv' % use)
    if not os.path.exists(pick):
        log('   answer_%s.csv was not made: handing in the car\'s own file' % use)
        pick = os.path.join(out, 'answer_car.csv')
    rows = read_answer(pick) if os.path.exists(pick) else []
    if not rows and pick != os.path.join(out, 'answer_car.csv'):
        log('   !! %s is empty: handing in the car\'s own file instead' % os.path.basename(pick))
        pick = os.path.join(out, 'answer_car.csv')
        rows = read_answer(pick) if os.path.exists(pick) else []
    off = check(rows, size)
    rows = clamp_rows(rows[:12], size)          # any line still off the court goes onto its edge
    bad = check(rows, size)
    final = os.path.expanduser('~/ANSWER_TO_HAND_IN.csv')
    write_answer(final, rows)
    shutil.copyfile(final, os.path.join(run, 'ANSWER_TO_HAND_IN.csv'))
    log('\n==> HAND IN: ~/ANSWER_TO_HAND_IN.csv  (from %s, %d lines%s%s)'
        % (os.path.basename(pick), len(rows), ', fixed: ' + '; '.join(off) if off else '',
           ', PROBLEMS: ' + '; '.join(bad) if bad else ', checked OK'))
    log(open(final).read().rstrip())
    with open(os.path.join(out, 'redo_report.txt'), 'w') as f:
        f.write('\n'.join(report) + '\n')


if __name__ == '__main__':
    args = sys.argv[1:]
    use = 'hybrid'
    if '--use' in args:
        k = args.index('--use')
        use = args[k + 1].lower() if k + 1 < len(args) else 'hybrid'
        del args[k:k + 2]
    if use not in ('hybrid', 'car', 'snap50', 'snap80', 'snap120', 'rays') or len(args) not in (1, 2):
        print(__doc__)
        sys.exit(1)
    main(args[0], args[1] if len(args) == 2 else None, use)
