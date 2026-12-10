#!/usr/bin/env python3
"""After a run with cards at KNOWN places (11 Dec court slot): how good was the answer file, and would
other answer settings (clamp / snap onto the pieces / snap distance) have done better? Laptop, no ROS.

    python3 tools/slot_review.py <run folder> <placements.csv>

<run folder>: ~/run_logs/mission_<MMDD_HHMMSS> (start_run.sh saved sar_run/ into it).
<placements.csv>: letter, piece, side, judges_x_cm, judges_y_cm, class_placed (fill in class_placed with
the card you put there: SAFE, THREAT, HOSTAGE, INJURED...). The judges' frame: origin at the red corner,
x along the short walls, y along the long walls, cm.

Answer lines are matched to placed cards of the same class, nearest first (within 1.5 m). Only the
answer settings are compared: none of this changes how the car drives.
"""
import csv
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
from sar_mission.core.answer_fix import clamp_to_court, snap_to_piece  # noqa: E402
from sar_mission.core.course import load_course  # noqa: E402

W, H = 9.72, 6.38            # squash court, arena frame: x along the long walls, red corner NW


def judges(ax, ay):
    return (H - ay) * 100.0, ax * 100.0


def match(lines, cards, gate=150.0):
    """lines: [(class, x_cm, y_cm)]; cards: [(letter, class, x_cm, y_cm)] -> (pairs, unmatched lines, missed)."""
    cand = sorted(((math.hypot(l[1] - c[2], l[2] - c[3]), i, j) for i, l in enumerate(lines)
                   for j, c in enumerate(cards) if l[0] == c[1]), key=lambda x: x[0])
    used_l, used_c, pairs = set(), set(), []
    for d, i, j in cand:
        if d <= gate and i not in used_l and j not in used_c:
            used_l.add(i)
            used_c.add(j)
            pairs.append((i, j, d))
    return pairs, [i for i in range(len(lines)) if i not in used_l], [j for j in range(len(cards)) if j not in used_c]


def score(lines, cards):
    pairs, extra, missed = match(lines, cards)
    errs = sorted(d for _, _, d in pairs)
    med = errs[len(errs) // 2] if errs else float('nan')
    return len(pairs), med, len(extra), len(missed), pairs, extra, missed


def main(run, placements):
    cards = []
    for r in csv.DictReader(open(placements)):
        cls = (r.get('class_placed') or '').strip().upper()
        if cls:
            cards.append((r['letter'], cls, float(r['judges_x_cm']), float(r['judges_y_cm'])))
    if not cards:
        print('fill in class_placed in %s (which card went where)' % placements)
        return
    d = os.path.join(run, 'sar_run')
    mt = json.load(open(os.path.join(d, 'map_targets.json')))
    raw = dict((int(r['id']), (r['class'], float(r['arena_x_m']), float(r['arena_y_m'])))
               for r in csv.DictReader(open(os.path.join(d, 'tracks.csv'))))
    course = load_course(os.path.join(HERE, '..', 'config', 'course_squash.yaml'))
    pieces = course['obstacles']
    ents = mt.get('targets') or []
    final = [(e['class'].upper(), e['x'] * 100.0, e['y'] * 100.0) for e in ents]
    print('== %s: %d answer lines, %d cards placed' % (os.path.basename(run.rstrip('/')), len(final), len(cards)))
    n, med, extra, missed, pairs, ex, mi = score(final, cards)
    for i, j, dist in sorted(pairs, key=lambda p: cards[p[1]][0]):
        print('   %s %-8s answered %4.0f cm off' % (cards[j][0], cards[j][1], dist))
    for j in mi:
        print('   %s %-8s MISSED (no answer line of that class within 1.5 m)' % (cards[j][0], cards[j][1]))
    for i in ex:
        print('   extra line: %s at (%.0f, %.0f) cm' % final[i])
    print('   -> %d of %d cards answered, median %.0f cm off, %d extra lines' % (n, len(cards), med, extra))

    # what-if: the same answer lines from the raw track positions, with other answer settings
    ids = [int(e['id']) for e in ents if int(e.get('id', -1)) in raw]
    if not ids:
        redo_files(d, cards)
        return
    print('\n   what the answer settings would have given (same lines, raw track positions):')
    variants = [('no fixes (raw)', None, False), ('clamp only', None, True), ('clamp + snap 0.5 m', 0.5, True),
                ('clamp + snap 0.8 m (car now)', 0.8, True), ('clamp + snap 1.2 m', 1.2, True)]
    for name, snap, clamp in variants:
        lines = []
        for i in ids:
            cls, ax, ay = raw[i]
            if snap:
                (ax, ay), _ = snap_to_piece(ax, ay, pieces, snap)
            if clamp:
                ax, ay = clamp_to_court(ax, ay, W, H)
            lines.append((cls.upper(),) + judges(ax, ay))
        n2, med2, extra2, missed2 = score(lines, cards)[:4]
        print('   %-30s %d of %d answered, median %4.0f cm off' % (name, n2, len(cards), med2))
    print('   (snap without the card\'s facing here: the car also uses which way each card faces)')
    redo_files(d, cards)


def redo_files(d, cards):
    """The files tools/answer_redo.py made (sar_run/redo/answer_*.csv), scored the same way."""
    rd = os.path.join(d, 'redo')
    if not os.path.isdir(rd):
        print('\n   (no redo/ folder: run tools/answer_redo.py <run folder> <bag folder> first to compare its files)')
        return
    print('\n   files from answer_redo.py:')
    for name in sorted(os.listdir(rd)):
        if not (name.startswith('answer_') and name.endswith('.csv')):
            continue
        lines = []
        for line in open(os.path.join(rd, name)):
            parts = [x.strip() for x in line.split(',')]
            if len(parts) == 3:
                try:
                    lines.append((parts[0].upper(), float(parts[1]), float(parts[2])))
                except ValueError:
                    pass
        n2, med2, extra2 = score(lines, cards)[:3]
        print('   %-24s %d of %d answered, median %4.0f cm off, %d extra lines' % (name, n2, len(cards), med2, extra2))


if __name__ == '__main__':
    if len(sys.argv) != 3:
        print(__doc__)
        sys.exit(1)
    main(sys.argv[1], sys.argv[2])
