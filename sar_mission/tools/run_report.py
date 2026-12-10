#!/usr/bin/env python3
"""After a run: load vs quality in one place, and one row per run in ~/run_logs/runs_summary.csv (8 Dec).

    python3 run_report.py                    # the newest run in ~/run_logs
    python3 run_report.py ~/run_logs/mission_1208_101500

Reads the run folder (jetson_summary.json from jetson_monitor.py, settings/ snapshot, frames/) and the
run's bag (~/bags/<same name>, read with sqlite: no ROS needed) and prints:
  load      CPU total / GPU / RAM / temperature (mean, p95, max), headroom, the busiest programs
  rates     depth scans/s, ZED odometry/s, classified card reads/min
  quality   localizer match while driving, share of time holding, tracking jumps, zone tape sightings
  settings  camera resolution, depth mode, downscale, depth scan pixel step, localizer settings
start_run.sh runs it when the launch ends. The CSV lets runs with different settings be compared.
"""
import csv
import glob
import json
import os
import re
import sqlite3
import struct
import sys

RUN_LOGS = os.path.expanduser(os.environ.get('SAR_RUN_LOGS', '~/run_logs'))
BAGS = os.path.expanduser(os.environ.get('SAR_BAGS', '~/bags'))


def cdr_string(b):
    n = struct.unpack_from('<I', b, 4)[0]
    return b[8:8 + n - 1].decode('utf-8', 'replace')


def bag_stats(bag_dir):
    dbs = glob.glob(os.path.join(bag_dir, '*.db3'))
    if not dbs:
        return {}
    db = sqlite3.connect(dbs[0])
    tp = dict((n, i) for i, n in db.execute('select id,name from topics'))
    out = {}
    t0, t1 = db.execute('select min(timestamp),max(timestamp) from messages').fetchone()
    if t0 is None:
        return {}
    out['bag_secs'] = round((t1 - t0) / 1e9)

    def times(name):
        if name not in tp:
            return []
        return [r[0] * 1e-9 for r in db.execute('select timestamp from messages where topic_id=? order by timestamp',
                                                (tp[name],))]

    def strings(name):
        if name not in tp:
            return []
        return [(r[0] * 1e-9, cdr_string(r[1])) for r in
                db.execute('select timestamp,data from messages where topic_id=? order by timestamp', (tp[name],))]

    def hz(ts):
        return round((len(ts) - 1) / (ts[-1] - ts[0]), 2) if len(ts) > 2 else 0.0

    # mission time: from WAIT -> anything else, else the whole bag
    st = strings('/sar/state')
    go = [t for t, s in st if s.split()[0] != 'WAIT']
    a = go[0] if go else t0 * 1e-9
    b = t1 * 1e-9
    out['drive_secs'] = round(b - a)
    sc = [t for t in times('/sar/scan') if t >= a]
    out['scan_hz'] = hz(sc)
    gaps = [y - x for x, y in zip(sc, sc[1:])]
    out['scan_gap_max_s'] = round(max(gaps), 2) if gaps else ''
    out['zed_odom_hz'] = hz([t for t in times('/zed/zed_node/odom') if t >= a])
    det = [t for t, s in strings('/sar/detections') if t >= a and '"probs"' in s]   # classified card reads
    out['det_per_min'] = round(60.0 * len(det) / max(1.0, b - a), 1)
    # the card detector's own messages (map_diff also publishes on /sar/detections, in frame sar_map):
    # one per processed camera frame, so their rate is its real frame rate
    cam, reads, backs, classes = [], 0, 0, {}
    for t, s in strings('/sar/detections'):
        if t < a:
            continue
        try:
            j = json.loads(s)
        except ValueError:
            continue
        if j.get('frame') == 'sar_map':
            continue
        cam.append(t)
        for it in j.get('items', []):
            if it.get('back'):
                backs += 1
            elif it.get('probs'):
                reads += 1
                c = max(it['probs'], key=it['probs'].get)
                classes[c] = classes.get(c, 0) + 1
    out['card_frames'] = len(cam)
    out['card_frames_per_s'] = round(len(cam) / max(1.0, b - a), 2)
    gaps = [y - x for x, y in zip(cam, cam[1:])]
    out['card_frame_gap_max_s'] = round(max(gaps), 1) if gaps else ''
    out['card_reads'] = reads
    out['card_backs'] = backs
    out['card_classes'] = ' '.join('%s:%d' % kv for kv in sorted(classes.items()))
    ex, hold, n, jumps, zones = [], 0, 0, 0, 0
    for t, s in strings('/sar/loc_status'):
        if t < a:
            continue
        try:
            j = json.loads(s)
        except ValueError:
            continue
        n += 1
        hold += j.get('state') == 'holding'
        if 'explained' in j:
            ex.append(float(j['explained']))
        jumps = max(jumps, int(j.get('tracking_jumps', 0)))
        zones += bool(j.get('zones'))
    out['loc_match_mean'] = round(sum(ex) / len(ex), 3) if ex else ''
    out['loc_holding_share'] = round(hold / n, 2) if n else ''
    out['tracking_jumps'] = jumps
    out['zone_updates'] = zones
    out['zone_point_msgs'] = len(times('/sar/mat_points'))
    out['mission_states'] = '>'.join(dict.fromkeys(s.split()[0] for t, s in st))
    return out


def settings_of(run_dir):
    out = {}
    sdir = os.path.join(run_dir, 'settings')
    try:
        import yaml
        car = yaml.safe_load(open(os.path.join(sdir, 'car.yaml')))
        zo = yaml.safe_load(open(os.path.join(sdir, 'zed_override.yaml')))
        gen = ((zo or {}).get('/**', {}).get('ros__parameters', {}) or {})
        out['pub_downscale'] = gen.get('general', {}).get('pub_downscale_factor', '')
        out['depth_mode_override'] = gen.get('depth', {}).get('depth_mode', '')
        out['pixel_step'] = car.get('depth_scan', {}).get('ros__parameters', {}).get('pixel_step', '')
        lp = car.get('localizer', {}).get('ros__parameters', {})
        for k in ('n_particles', 'sigma_hit', 'max_step', 'max_turn_deg', 'update_dist', 'min_explained', 'max_range',
                  'beam_step', 'zone_landmarks'):
            if k in lp:
                out['loc_' + k] = lp[k]
    except (OSError, ImportError, AttributeError, TypeError):
        pass
    try:
        for line in open(os.path.join(sdir, 'launch_args.txt')):
            k, _, v = line.partition(':')
            if k.strip() in ('zed_profile', 'detector', 'start_corner', 'cards', 'people', 'exit_colour',
                             'region_threads', 'detector_nice') or (k.strip() == 'pixel_step' and v.strip()):
                out[k.strip()] = v.strip()
    except OSError:
        pass
    try:
        out['git'] = open(os.path.join(sdir, 'git.txt')).readline().strip()[:40]
    except OSError:
        pass
    return out


def run_log_text(run_dir):
    """start_run.sh's log of this run (it names the run folder), or ''."""
    logs = sorted(glob.glob(os.path.join(RUN_LOGS, 'run_*.log')), key=os.path.getmtime)
    name = os.path.basename(run_dir.rstrip('/'))
    for path in reversed(logs):              # newest first: normally the newest log is this run's
        txt = open(path, errors='replace').read()
        if name in txt:
            return txt
    return ''


def from_log(txt):
    """10 Dec: what the new localizer hold and exit check did, from the run log."""
    out = {}
    if not txt:
        return out
    jumps = re.findall(r'ZED tracking jumped \(([^)]*)\)', txt)
    out['tracking_jump_msgs'] = len(jumps)
    out['held_motors_stopped'] = sum('motors on stop' in j for j in jumps)
    gates = re.findall(r'\[\s*([\d.]+)s\] (?:chose|changed) exit gate: (\w+) \(([^)\n]*)', txt)
    if gates:
        out['exit_gate'] = '%s at %ss (%s)' % (gates[-1][1], gates[-1][0], gates[-1][2][:40])
    done = re.findall(r'\[\s*([\d.]+)s\] EXITED through the (\w+) gate', txt)
    if done:
        out['exit_result'] = 'whole car in the %s zone at %ss' % (done[-1][1], done[-1][0])
    elif gates:
        out['exit_result'] = 'NOT finished (no "EXITED": the car never counted itself fully inside the zone)'
    return out


def answer_review(run_dir):
    """10 Dec: the answer file next to the cards' raw positions: what clamping onto the court, snapping
    onto the pieces and merging duplicates did (sar_run/ saved into the run folder by start_run.sh)."""
    out = {}
    d = os.path.join(run_dir, 'sar_run')
    try:
        mt = json.load(open(os.path.join(d, 'map_targets.json')))
        raw = dict((int(r['id']), (float(r['arena_x_m']), float(r['arena_y_m'])))
                   for r in csv.DictReader(open(os.path.join(d, 'tracks.csv'))))
    except (OSError, ValueError, KeyError):
        return out
    # a run that doesn't write answers (parked tests) leaves the last mission's: not this run's
    m = re.search(r'_(\d{2})(\d{2})_(\d{2})(\d{2})(\d{2})$', os.path.basename(run_dir.rstrip('/')))
    w = re.match(r'\d{4}-(\d{2})-(\d{2}) (\d{2}):(\d{2}):(\d{2})', str(mt.get('written_at', '')))
    if m and w and tuple(map(int, w.groups())) < tuple(map(int, m.groups())):
        out['answer_lines'] = 'none written this run (the answer file is from an earlier run)'
        return out
    ents = mt.get('targets') or []
    out['answer_lines'] = len(ents)
    cl = {}
    for e in ents:
        cl[e['class']] = cl.get(e['class'], 0) + 1
    out['answer_classes'] = ' '.join('%s:%d' % kv for kv in sorted(cl.items()))
    # the judges' frame: origin at the red zone's corner, x along the short walls (cm in the file, m here)
    W, H, red = 9.72, 6.38, 'NW'
    try:
        import yaml
        c = yaml.safe_load(open(os.path.join(run_dir, 'settings', 'course_squash.yaml')))
        W, H = [float(v) for v in c.get('arena_size', (W, H))]
        red = next((k for k, v in (c.get('corner_colours') or {}).items() if v == 'red'), red)
    except (OSError, ImportError, ValueError, TypeError, AttributeError):
        pass
    if mt.get('answer_frame') != 'red_corner':
        return out

    def judges(ax, ay):
        jx = H - ay if red.upper().startswith('N') else ay
        jy = W - ax if red.upper().endswith('E') else ax
        return jx, jy
    out['answer_outside_court'] = sum(1 for e in ents if not (0 <= e['x'] <= H and 0 <= e['y'] <= W))
    shifts = []
    for e in ents:
        if int(e.get('id', -1)) in raw:
            rx, ry = judges(*raw[int(e['id'])])
            shifts.append(((rx - e['x']) ** 2 + (ry - e['y']) ** 2) ** 0.5)
    moved = [v for v in shifts if v > 0.05]
    out['answer_moved'] = ('%d of %d lines moved onto a piece / the court (mean %.2f m, max %.2f m)'
                           % (len(moved), len(shifts), sum(moved) / len(moved), max(moved))) if moved else \
        '0 of %d lines moved' % len(shifts)
    return out


def zed_from_log(run_dir):
    """The ZED wrapper prints what it applied; car.launch logs go to ~/.ros/log and start_run's tee log."""
    out = {}
    for txt in [run_log_text(run_dir)]:
        if not txt:
            continue
        for key, col in (('Camera resolution', 'zed_resolution'), ('Camera framerate', 'zed_fps'),
                         ('Depth mode', 'zed_depth_mode'), ('Publishing downscale factor', 'zed_downscale')):
            m = re.findall(re.escape(key) + r'[^:\n]*:\s*([^\n\x1b]+)', txt)
            if m:
                out[col] = m[-1].strip()[:20]
        m = re.findall(r'START CHECK[^\n]*?(\d+)% of beams', txt)
        if m:
            out['start_check_%'] = int(m[-1])
        break
    return out


def main():
    if len(sys.argv) > 1:
        run_dir = os.path.expanduser(sys.argv[1])
    else:
        cands = [d for d in glob.glob(os.path.join(RUN_LOGS, '*_*')) if os.path.isdir(d)
                 and os.path.exists(os.path.join(d, 'settings'))]
        if not cands:
            print('no run folders in %s' % RUN_LOGS)
            return
        run_dir = max(cands, key=os.path.getmtime)
    name = os.path.basename(run_dir.rstrip('/'))
    row = {'run': name}
    try:
        js = json.load(open(os.path.join(run_dir, 'jetson_summary.json')))
    except (OSError, ValueError):
        js = {}
    for k in ('cpu_total_%', 'gpu_%', 'emc_%', 'ram_mb', 'temp_cpu_c', 'temp_gpu_c', 'vdd_in_mw'):
        if k in js:
            row[k + '_mean'] = js[k]['mean']
            row[k + '_p95'] = js[k]['p95']
            row[k + '_max'] = js[k]['max']
    procs = sorted(((v['mean'], k[4:-2]) for k, v in js.items() if k.startswith('cpu_') and k.endswith('_%')
                    and k not in ('cpu_total_%', 'cpu_tegra_%')), reverse=True)
    row['busiest'] = '; '.join('%s %.0f%%' % (p, m) for m, p in procs[:6])
    if 'headroom' in js:
        row['cpu_headroom_%'] = js['headroom']['cpu_%_left_at_p95']
        row['gpu_headroom_%'] = js['headroom']['gpu_%_left_at_p95']
    row.update(bag_stats(os.path.join(BAGS, name)))
    row.update(zed_from_log(run_dir))
    try:                                      # 10 Dec additions: a bug here must not cost the report
        row.update(from_log(run_log_text(run_dir)))
        row.update(answer_review(run_dir))
    except Exception as e:
        row['report_extra_error'] = str(e)[:80]
    row.update(settings_of(run_dir))
    row['frames'] = len(glob.glob(os.path.join(run_dir, 'frames', '*_rgb.jpg')))
    print('== run %s' % name)
    for k, v in row.items():
        print('  %-24s %s' % (k, v))
    with open(os.path.join(run_dir, 'report.json'), 'w') as f:
        json.dump(row, f, indent=1)
    path = os.path.join(RUN_LOGS, 'runs_summary.csv')
    rows = []
    if os.path.exists(path):
        rows = [r for r in csv.DictReader(open(path)) if r.get('run') != name]
    rows.append(dict((k, str(v)) for k, v in row.items()))
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print('  -> %s (%d runs)' % (path, len(rows)))
    if row.get('card_frames') == 0 and row.get('bag_secs', 0) > 40 and row.get('detector', 'true') != 'false':
        # 9 Dec: the recognizer failed to load in 8 runs and only a warning every 30 s said so
        print('\n  !! NO CARD FRAMES THIS RUN: the card detector read nothing. Look for "CARD READING IS OFF"'
              '\n  !! or "card matcher not available" near the start of the log.')
    elif row.get('card_frames') == 0 and row.get('drive_secs', 0):
        print('\n  !! THE CARD DETECTOR DID NOT RUN: no card could be read this run.'
              '\n  !! Start without detector:=false (7 Dec 13:14: the full run had it off).')
    elif row.get('card_frames') and row.get('card_frames_per_s', 0) < 0.5:
        print('\n  ! card detector slow: %.2f frames/s (want >= 1); see the board_detector lines in the log'
              % row['card_frames_per_s'])
    if row.get('scan_hz') and row['scan_hz'] < 5.0:
        # 9 Dec: with the detector reading, the CPU sat at 570-590% and the depth scan fell to 4.0-4.5/s
        print('\n  ! depth scan slow: %.1f scans/s (want >= 5): the driver steers on these' % row['scan_hz'])


if __name__ == '__main__':
    main()
