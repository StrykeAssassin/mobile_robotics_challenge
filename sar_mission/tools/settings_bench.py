#!/usr/bin/env python3
"""Camera and depth-scan settings benchmark: quality vs Jetson load, one setting at a time (8 Dec).

The camera settings (resolution, frame rate, depth mode, ...) can't be judged from recordings: the bags
hold no images. This runs on the car with the car standing still on a start mark, for each setting:
launches the stack (manual, nothing drives), waits for it to settle, measures for --secs, stops it,
and writes one CSV row. The installed config files are backed up first and put back at the end, even
after Ctrl+C.

    # car on the yellow mark, facing blue; remote_control + car_control NOT needed (nothing drives)
    python3 ~/mobile_robotics_challenge/sar_mission/tools/settings_bench.py --corner yellow
    python3 .../settings_bench.py --corner yellow --only baseline,quality,ultra    # a subset
    python3 .../settings_bench.py --list

Quality columns (higher is better unless noted):
  scan_hz        depth scans per second (/sar/scan)       odom_hz   ZED odometry per second
  on_map         share of scan beams within 0.15 m of the map at the start mark (sensor accuracy)
  start_check    the localizer's START CHECK % (its own score at the mark)
  beams_valid    share of the 110 beams that see something (depth coverage)
  range_noise_cm median std of each beam's range over the window (depth noise; LOWER is better)
  det_per_min    card detector results per minute (cards on the court help; else it is just the rate)
Load columns: cpu_total_% (all cores, 600% = full Xavier NX), per-process CPU %, gpu_% (tegrastats
GR3D), ram_mb, temp_c. Settings that don't change quality but cost load are the ones to drop.
"""
import argparse
import csv
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)

# name -> (ZED wrapper overrides {section: {key: value}}, car.yaml overrides {node: {key: value}}, note)
SETTINGS = [
    ('baseline', {}, {}, 'what ran on 7 Dec: HD720 @30, published 640x360 @15, PERFORMANCE, pixel_step 4'),
    ('quality', {'depth': {'depth_mode': 'QUALITY'}}, {}, 'better depth, more GPU'),
    ('ultra', {'depth': {'depth_mode': 'ULTRA'}}, {}, 'best classic depth, most GPU'),
    ('pub_full', {'general': {'pub_downscale_factor': 1.0}}, {},
     'images at 1280x720: cards read in 80% of frames vs 58% (2 Dec offline), more CPU everywhere'),
    ('pixel_step_2', {}, {'depth_scan': {'pixel_step': 2}}, 'denser depth scan, ~4x its CPU'),
    ('pixel_step_6', {}, {'depth_scan': {'pixel_step': 6}}, 'lighter depth scan'),
    ('grab_15fps', {'general': {'grab_frame_rate': 15}}, {}, 'camera at 15 fps: less GPU, slower odometry'),
    ('vga', {'general': {'grab_resolution': 'VGA', 'pub_downscale_factor': 1.0}}, {},
     '672x376 grab, published full: lightest'),
    ('conf_30', {'depth': {'depth_confidence': 30}}, {}, 'drop more uncertain depth (less noise, fewer beams)'),
    ('conf_80', {'depth': {'depth_confidence': 80}}, {}, 'keep more depth (more beams, more noise)'),
    ('neural', {'depth': {'depth_mode': 'NEURAL'}}, {},
     'AI depth: heaviest; the first launch optimises the model for minutes. Only with --neural'),
]

ZED_LOG_KEYS = [('Camera resolution', 'res'), ('Camera framerate', 'fps'), ('Depth mode', 'depth_mode'),
                ('Publishing downscale factor', 'downscale'), ('[DYN] Depth Confidence', 'depth_conf')]
PROCS = ['zed_wrapper', 'depth_scan', 'localizer', 'board_detector', 'exit_detector', 'target_tracker',
         'map_diff', 'path_planner', 'local_driver']


def share():
    out = subprocess.run(['bash', '-c', 'source /opt/ros/foxy/setup.bash; source ~/ros2_ws/install/setup.bash; '
                          'ros2 pkg prefix sar_mission'], capture_output=True, text=True).stdout.strip()
    return os.path.join(out, 'share', 'sar_mission', 'config')


def yaml_edit(path, overrides, ros_node=None):
    """Set keys in a ROS params yaml (nested dicts) in place."""
    import yaml
    with open(path) as f:
        d = yaml.safe_load(f) or {}
    if ros_node is None:                                     # zed_override.yaml: /**: ros__parameters
        root = d.setdefault('/**', {}).setdefault('ros__parameters', {})
        for sec, kv in overrides.items():
            root.setdefault(sec, {}).update(kv)
    else:
        for node, kv in overrides.items():
            d.setdefault(node, {}).setdefault('ros__parameters', {}).update(kv)
    with open(path, 'w') as f:
        yaml.safe_dump(d, f, sort_keys=False)


class Probe(object):
    """Collects topics for a window (runs rclpy in this process)."""

    def __init__(self):
        import rclpy
        from rclpy.node import Node
        from rclpy.qos import qos_profile_sensor_data
        from nav_msgs.msg import Odometry
        from sensor_msgs.msg import LaserScan
        from std_msgs.msg import String
        rclpy.init()
        self.rclpy = rclpy
        self.node = Node('settings_bench')
        self.reset()
        self.node.create_subscription(LaserScan, '/sar/scan', self.on_scan, qos_profile_sensor_data)
        self.node.create_subscription(Odometry, '/zed/zed_node/odom', lambda m: self.t_odom.append(time.time()),
                                      qos_profile_sensor_data)
        self.node.create_subscription(String, '/sar/detections', self.on_det, qos_profile_sensor_data)

    def reset(self):
        self.scans, self.t_scan, self.t_odom, self.t_det = [], [], [], []
        self.meta = None

    def on_scan(self, m):
        import numpy as np
        self.t_scan.append(time.time())
        self.scans.append(np.array(m.ranges, dtype=float))
        self.meta = (m.angle_min, m.angle_increment, m.range_min, m.range_max)

    def on_det(self, m):
        try:
            d = json.loads(m.data)
        except ValueError:
            return
        if str(d.get('frame', '')).startswith('zed'):
            self.t_det.append(time.time())

    def spin_for(self, secs):
        end = time.time() + secs
        while time.time() < end:
            self.rclpy.spin_once(self.node, timeout_sec=0.1)


def rate(ts):
    return (len(ts) - 1) / (ts[-1] - ts[0]) if len(ts) > 2 else 0.0


def scan_quality(scans, meta, mark, offset=(0.2, 0.0)):
    import numpy as np
    from sar_mission.core.course import course_prior, load_course
    if not scans or meta is None:
        return {}
    c = load_course(os.path.join(REPO, 'config', 'course_squash.yaml'))
    pm = course_prior(c, res=0.05)
    R = np.array([s for s in scans if len(s) == len(scans[0])])
    R[~np.isfinite(R)] = np.nan
    R[(R <= 0.3) | (R > 6.0)] = np.nan
    ang = meta[0] + meta[1] * np.arange(R.shape[1])
    valid = np.isfinite(R)
    on = []
    cy, sy = math.cos(mark.yaw), math.sin(mark.yaw)
    for r in R:
        ok = np.isfinite(r) & (r < 4.5)
        if ok.sum() < 8:
            continue
        bx, by = offset[0] + r[ok] * np.cos(ang[ok]), offset[1] + r[ok] * np.sin(ang[ok])
        d = pm.dist_at(mark.x + cy * bx - sy * by, mark.y + sy * bx + cy * by)
        on.append(float(np.mean(d < 0.15)))
    with np.errstate(all='ignore'):
        import warnings
        warnings.simplefilter('ignore')
        std = np.nanstd(R, axis=0)
        cnt = valid.sum(axis=0)
    noise = np.nanmedian(std[cnt > 0.8 * len(R)]) if np.any(cnt > 0.8 * len(R)) else float('nan')
    return {'on_map': round(float(np.mean(on)), 3) if on else '',
            'beams_valid': round(float(valid.mean()), 3),
            'range_noise_cm': round(100 * float(noise), 1) if np.isfinite(noise) else ''}


class Load(object):
    """CPU per process (from /proc), total CPU, and tegrastats (GPU, RAM, temperature) over a window."""

    def __init__(self):
        self.samples = []
        self.teg = []
        self.stop = False

    def _proc_ticks(self):
        out = {}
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
            if name:
                out[name] = out.get(name, 0) + int(st[11]) + int(st[12])
        with open('/proc/stat') as f:
            cpu = [int(v) for v in f.readline().split()[1:]]
        return out, sum(cpu), cpu[3] + cpu[4]

    def run(self, secs):
        hz = os.sysconf('SC_CLK_TCK')
        ncpu = os.cpu_count() or 6
        teg = None
        if shutil.which('tegrastats'):
            teg = subprocess.Popen(['tegrastats', '--interval', '1000'], stdout=subprocess.PIPE, text=True)
            threading.Thread(target=lambda: [self.teg.append(line) for line in teg.stdout], daemon=True).start()
        a, ta, ia = self._proc_ticks()
        t0 = time.time()
        time.sleep(secs)
        b, tb, ib = self._proc_ticks()
        dt = time.time() - t0
        if teg:
            teg.terminate()
        res = {'cpu_total_%': round(100.0 * ncpu * (1 - (ib - ia) / max(1, tb - ta)), 0)}
        for p in PROCS:
            res['cpu_%s_%%' % p] = round(100.0 * (b.get(p, 0) - a.get(p, 0)) / hz / dt, 0)
        gpu = [int(m.group(1)) for m in (re.search(r'GR3D_FREQ (\d+)%', l) for l in self.teg) if m]
        ram = [int(m.group(1)) for m in (re.search(r'RAM (\d+)/', l) for l in self.teg) if m]
        temp = [float(m.group(1)) for m in (re.search(r'CPU@([\d.]+)C', l) for l in self.teg) if m]
        res['gpu_%'] = round(sum(gpu) / len(gpu), 0) if gpu else ''
        res['ram_mb'] = max(ram) if ram else ''
        res['temp_c'] = max(temp) if temp else ''
        return res


def zed_applied(log_path):
    out = {}
    try:
        txt = open(log_path, errors='replace').read()
    except OSError:
        return out
    for key, col in ZED_LOG_KEYS:
        m = re.findall(re.escape(key) + r'[^:]*:\s*([^\n\x1b]+)', txt)
        if m:
            out['zed_' + col] = m[-1].strip()[:20]
    m = re.findall(r'START CHECK[^\n]*?(\d+)% of beams', txt)
    out['start_check'] = int(m[-1]) if m else ''
    return out


def stop_stack():
    subprocess.run(['bash', '-c', 'pkill -INT -f "ros2 launch sar_mission car.launch.py"; sleep 6; '
                    'pkill -KILL -f "sar_mission/lib/sar_mission/" ; pkill -KILL -f zed_wrapper; true'])
    time.sleep(3)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--corner', default='yellow', help='start colour or SW/SE/NE/NW (car standing on its mark)')
    ap.add_argument('--mark', default='', help='x,y,heading_deg of where the car really stands (default: the '
                    'course file mark of --corner)')
    ap.add_argument('--only', default='', help='comma list of setting names')
    ap.add_argument('--secs', type=float, default=30.0, help='measuring window per setting')
    ap.add_argument('--settle', type=float, default=45.0, help='wait after launch before measuring')
    ap.add_argument('--detector', default='true', help='card detector on (true: the real load)')
    ap.add_argument('--neural', action='store_true', help='include NEURAL depth (slow first start)')
    ap.add_argument('--out', default=os.path.expanduser('~/run_logs/settings_bench_%s.csv'
                                                         % time.strftime('%m%d_%H%M')))
    ap.add_argument('--list', action='store_true')
    a = ap.parse_args()
    todo = [s for s in SETTINGS if (a.neural or s[0] != 'neural')]
    if a.only:
        names = a.only.split(',')
        todo = [s for s in SETTINGS if s[0] in names]
    if a.list:
        for name, z, c, note in SETTINGS:
            print('%-14s %s' % (name, note))
        return
    from sar_mission.core.course import load_course
    course = load_course(os.path.join(REPO, 'config', 'course_squash.yaml'))
    corner = a.corner.upper()
    if corner not in course['starts']:
        corner = next(k for k, v in course['corner_colours'].items() if v == a.corner.lower())
    mark = course['starts'][corner]
    if a.mark:
        from sar_mission.core.geometry import Pose2D
        x, y, h = (float(v) for v in a.mark.split(','))
        mark = Pose2D(x, y, math.radians(h))
    print('car on %s at (%.2f, %.2f) %.0f deg' % (corner, mark.x, mark.y, math.degrees(mark.yaw)))

    cfg = share()
    files = [os.path.join(cfg, 'zed_override.yaml'), os.path.join(cfg, 'car.yaml')]
    backups = [f + '.bench_backup' for f in files]
    for f, b in zip(files, backups):
        shutil.copy2(f, b)

    def restore(*_):
        stop_stack()
        for f, b in zip(files, backups):
            if os.path.exists(b):
                shutil.copy2(b, f)
                os.remove(b)
        print('config files restored')
        sys.exit(0)

    signal.signal(signal.SIGINT, restore)
    signal.signal(signal.SIGTERM, restore)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    probe = Probe()
    rows = []
    try:
        for name, zed, car, note in todo:
            for f, b in zip(files, backups):
                shutil.copy2(b, f)
            if zed:
                yaml_edit(files[0], zed)
            if car:
                yaml_edit(files[1], car, ros_node=True)
            log = os.path.expanduser('~/run_logs/bench_%s.log' % name)
            print('\n== %s: %s' % (name, note), flush=True)
            subprocess.Popen(['bash', '-c', 'source /opt/ros/foxy/setup.bash; source ~/ros2_ws/install/setup.bash; '
                              'exec ros2 launch sar_mission car.launch.py prior_map:=course launch_zed:=true '
                              'manual:=true bag:=false detector:=%s start_corner:=%s > %s 2>&1'
                              % (a.detector, corner, log)], start_new_session=True)
            settle = a.settle * (6 if name == 'neural' else 1)
            probe.spin_for(settle)
            probe.reset()
            load = Load()
            t = threading.Thread(target=lambda: setattr(load, 'res', load.run(a.secs)))
            t.start()
            probe.spin_for(a.secs)
            t.join()
            row = {'setting': name, 'scan_hz': round(rate(probe.t_scan), 2), 'odom_hz': round(rate(probe.t_odom), 1),
                   'det_per_min': round(60.0 * len(probe.t_det) / a.secs, 1)}
            row.update(scan_quality(probe.scans, probe.meta, mark))
            row.update(zed_applied(log))
            row.update(getattr(load, 'res', {}))
            row['note'] = note
            rows.append(row)
            print('   ' + ', '.join('%s %s' % kv for kv in row.items() if kv[0] not in ('note',)), flush=True)
            stop_stack()
            keys = list(dict.fromkeys(k for r in rows for k in r))
            with open(a.out, 'w', newline='') as f:
                w = csv.DictWriter(f, fieldnames=keys)
                w.writeheader()
                w.writerows(rows)
    finally:
        for f, b in zip(files, backups):
            if os.path.exists(b):
                shutil.copy2(b, f)
                os.remove(b)
    print('\nresults: %s (config files restored)' % a.out)


if __name__ == '__main__':
    main()
