#!/usr/bin/env python3
"""Jetson load logger: one CSV row per second for the whole run, and a summary when it stops (8 Dec).

Started by car.launch.py (monitor:=true, the default) into the run's folder ~/run_logs/<bag name>/,
or by hand:  python3 jetson_monitor.py --out ~/run_logs/test    (Ctrl+C to stop; summary.json written)

Per second: total CPU (600% = all six Xavier NX cores), each core's load and clock, GPU (GR3D), memory
bus (EMC), RAM, temperatures and power from tegrastats; CPU % and memory of each of our programs from
/proc. The summary gives mean / 95th percentile / max of each, and how much headroom was left: the
numbers for deciding how far the camera and detector settings can be pushed.
"""
import argparse
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time

PROCS = ['zed_wrapper', 'depth_scan', 'localizer', 'board_detector', 'exit_detector', 'target_tracker',
         'map_diff', 'path_planner', 'local_driver', 'mission_manager', 'run_recorder', 'ros2 bag', 'car_control',
         'micro_ros_agent']


def parse_tegrastats(line):
    """One tegrastats line -> dict (keys missing when the line lacks them)."""
    d = {}
    m = re.search(r'RAM (\d+)/(\d+)MB', line)
    if m:
        d['ram_mb'], d['ram_total_mb'] = int(m.group(1)), int(m.group(2))
    m = re.search(r'SWAP (\d+)/(\d+)MB', line)
    if m:
        d['swap_mb'] = int(m.group(1))
    m = re.search(r'CPU \[([^\]]*)\]', line)
    if m:
        cores = m.group(1).split(',')
        for i, c in enumerate(cores):
            cm = re.match(r'\s*(\d+)%@(\d+)', c)
            if cm:
                d['core%d_%%' % i] = int(cm.group(1))
                d['core%d_mhz' % i] = int(cm.group(2))
            else:
                d['core%d_%%' % i] = 'off'
        loads = [d['core%d_%%' % i] for i in range(len(cores)) if isinstance(d.get('core%d_%%' % i), int)]
        d['cpu_cores_on'] = len(loads)
        d['cpu_tegra_%'] = sum(loads)
    m = re.search(r'EMC_FREQ (\d+)%', line)
    if m:
        d['emc_%'] = int(m.group(1))
    m = re.search(r'GR3D_FREQ (\d+)%(?:@(\d+))?', line)
    if m:
        d['gpu_%'] = int(m.group(1))
        if m.group(2):
            d['gpu_mhz'] = int(m.group(2))
    for name, val in re.findall(r'(\w+)@(-?[\d.]+)C', line):
        d['temp_%s_c' % name.lower()] = float(val)
    for name, cur in re.findall(r'(VDD_\w+|POM_\w+) (\d+)/\d+', line):
        d['%s_mw' % name.lower()] = int(cur)
    return d


class ProcStats(object):
    """CPU % (of one core) and RSS of each named program, from /proc, between two calls."""

    def __init__(self):
        self.hz = os.sysconf('SC_CLK_TCK')
        self.page = os.sysconf('SC_PAGE_SIZE')
        self.prev = None
        self.prev_t = None
        self.prev_total = None

    def sample(self):
        ticks, rss = {}, {}
        for pid in os.listdir('/proc'):
            if not pid.isdigit():
                continue
            try:
                with open('/proc/%s/cmdline' % pid, 'rb') as f:
                    cmd = f.read().replace(b'\0', b' ').decode('utf-8', 'replace')
                with open('/proc/%s/stat' % pid) as f:
                    st = f.read().rsplit(')', 1)[1].split()
            except OSError:
                continue
            name = next((p for p in PROCS if p in cmd), None)
            if name and 'jetson_monitor' not in cmd:
                ticks[name] = ticks.get(name, 0) + int(st[11]) + int(st[12])
                rss[name] = rss.get(name, 0) + int(st[21]) * self.page
        with open('/proc/stat') as f:
            cpu = [int(v) for v in f.readline().split()[1:]]
        total, idle = sum(cpu), cpu[3] + cpu[4]
        now = time.time()
        out = {}
        if self.prev is not None:
            dt = now - self.prev_t
            for p in PROCS:
                if p in ticks or p in self.prev:
                    out['cpu_%s_%%' % p.replace(' ', '_')] = round(
                        100.0 * (ticks.get(p, 0) - self.prev.get(p, 0)) / self.hz / dt, 1)
                    out['mem_%s_mb' % p.replace(' ', '_')] = round(rss.get(p, 0) / 1e6, 0)
            dtot, didle = total - self.prev_total[0], idle - self.prev_total[1]
            out['cpu_total_%'] = round(100.0 * os.sysconf('SC_NPROCESSORS_ONLN') * (1 - didle / max(1, dtot)), 1)
        self.prev, self.prev_t, self.prev_total = ticks, now, (total, idle)
        return out


def snapshot_power_mode():
    out = {}
    for cmd, key in ((['nvpmodel', '-q'], 'nvpmodel'), (['jetson_clocks', '--show'], 'jetson_clocks')):
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=5)
            out[key] = (r.stdout + r.stderr).strip()[:600]
        except (OSError, subprocess.SubprocessError):
            out[key] = 'n/a'
    return out


def summarise(rows):
    keys = sorted(set(k for r in rows for k in r if k != 't'))
    out = {}
    for k in keys:
        v = sorted(float(r[k]) for r in rows if isinstance(r.get(k), (int, float)))
        if not v:
            continue
        out[k] = {'mean': round(sum(v) / len(v), 1), 'p95': round(v[int(round(0.95 * (len(v) - 1)))], 1),
                  'max': round(v[-1], 1)}
    ncpu = os.sysconf('SC_NPROCESSORS_ONLN')
    if 'cpu_total_%' in out:
        out['headroom'] = {'cpu_%_left_at_p95': round(100 * ncpu - out['cpu_total_%']['p95'], 0),
                           'gpu_%_left_at_p95': round(100 - out.get('gpu_%', {}).get('p95', 0), 0)}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', required=True, help='folder for jetson.csv and jetson_summary.json')
    ap.add_argument('--period', type=float, default=1.0)
    a = ap.parse_args()
    out = os.path.expanduser(a.out)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, 'power_mode.txt'), 'w') as f:
        for k, v in snapshot_power_mode().items():
            f.write('== %s\n%s\n' % (k, v))
    latest = {}
    teg = None
    try:
        teg = subprocess.Popen(['tegrastats', '--interval', str(int(1000 * a.period))], stdout=subprocess.PIPE,
                               stderr=subprocess.DEVNULL, text=True)

        def reader():
            for line in teg.stdout:
                latest.clear()
                latest.update(parse_tegrastats(line))
        threading.Thread(target=reader, daemon=True).start()
    except OSError:
        teg = None
    procs = ProcStats()
    rows = []
    stop = {'now': False}

    def finish(*_):
        stop['now'] = True
    signal.signal(signal.SIGINT, finish)
    signal.signal(signal.SIGTERM, finish)
    # one JSON line per second while running (nothing lost if the car is switched off), the CSV at the end
    jl_path = os.path.join(out, 'jetson.jsonl')
    t0 = time.time()
    with open(jl_path, 'w') as f:
        while not stop['now']:
            time.sleep(max(0.0, a.period - ((time.time() - t0) % a.period)))
            row = {'t': round(time.time(), 2)}
            row.update(latest)
            row.update(procs.sample())
            if len(row) < 2:
                continue
            rows.append(row)
            f.write(json.dumps(row) + '\n')
            f.flush()
    keys = ['t'] + sorted(set(k for r in rows for k in r if k != 't'))
    with open(os.path.join(out, 'jetson.csv'), 'w') as f:
        f.write(','.join(keys) + '\n')
        for r in rows:
            f.write(','.join(str(r.get(k, '')) for k in keys) + '\n')
    if teg is not None:
        teg.terminate()
    s = summarise(rows)
    s['seconds'] = len(rows)
    with open(os.path.join(out, 'jetson_summary.json'), 'w') as f:
        json.dump(s, f, indent=1)
    keys = ['cpu_total_%', 'gpu_%', 'emc_%', 'ram_mb', 'temp_cpu_c', 'temp_gpu_c', 'vdd_in_mw'] + \
        sorted(k for k in s if k.startswith('cpu_') and k not in ('cpu_total_%', 'cpu_tegra_%', 'cpu_cores_on'))
    print('jetson_monitor: %d s logged to %s' % (len(rows), out))
    for k in keys:
        if k in s:
            print('  %-28s mean %7.1f  p95 %7.1f  max %7.1f' % (k, s[k]['mean'], s[k]['p95'], s[k]['max']))
    if 'headroom' in s:
        print('  headroom at p95: CPU %s%% of %d%%, GPU %s%%' % (s['headroom']['cpu_%_left_at_p95'],
                                                              100 * os.sysconf('SC_NPROCESSORS_ONLN'),
                                                              s['headroom']['gpu_%_left_at_p95']))
    sys.stdout.flush()


if __name__ == '__main__':
    main()
