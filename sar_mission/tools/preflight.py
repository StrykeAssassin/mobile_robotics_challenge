#!/usr/bin/env python3
"""Checks before a run (start_run.sh calls it with the launch arguments). 9 Dec: the car ran the code from
before the 3 newest commits (they were never pushed), so zed_profile:=lite_ultra quietly fell back to the
default camera and region_threads:=0 was silently ignored, and nobody could tell until the session was over.

    python3 preflight.py zed_profile:=lite region_threads:=0

Prints the code version the car is on, then checks:
  * every launch argument is one car.launch.py knows, and a zed_profile has its file      (else: STOP)
  * the reference cards are in the build                                                   (else: STOP)
  * the build matches the repo (the ROS workspace holds a COPY: a pull without
    cp -r + colcon build leaves the old code running)                                     (else: ASK)
Exit code 0 = all fine, 1 = ask before going on, 2 = stop.

10 Dec: also WARNS (never stops or asks: a run started over ssh can't answer) about what cost us runs:
  * region_threads:=0 (the detector's worker threads off: slower card reading)
  * a process eating CPU before the run (the Settings window, the crash reporter, joy_node spinning
    with the controller off: 2 of 6 cores gone, depth scans at 2.6/s)
  * remote_control (micro_ros_agent) or car_control not running, or running twice
  * the Arduino's USB port missing; a mission still running from before
"""
import glob
import os
import re
import subprocess
import sys

REPO = os.path.expanduser(os.environ.get('SAR_REPO', '~/mobile_robotics_challenge'))
WS = os.path.expanduser(os.environ.get('SAR_WS', '~/ros2_ws'))


def pkg_dirs(repo=REPO, ws=WS):
    src = os.path.join(repo, 'sar_mission')
    share = os.path.join(ws, 'install', 'sar_mission', 'share', 'sar_mission')
    lib = glob.glob(os.path.join(ws, 'install', 'sar_mission', 'lib', 'python3*', 'site-packages', 'sar_mission'))
    return src, share, (lib[0] if lib else None)


def version(repo=REPO):
    def git(*a):
        try:
            return subprocess.run(['git', '-C', repo] + list(a), capture_output=True, text=True,
                                  timeout=5).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return ''
    return git('log', '-1', '--format=%h %s (%cr)'), [l for l in git('status', '--short').splitlines()
                                                      if '__pycache__' not in l and not l.startswith('??')]


def build_mismatches(src, share, lib):
    """Files whose installed copy differs from the repo's (or is missing)."""
    pairs = []
    for f in glob.glob(os.path.join(src, 'config', '*.yaml')) + glob.glob(os.path.join(src, 'config', 'zed_profiles', '*.yaml')) + \
            glob.glob(os.path.join(src, 'config', 'modes', '*.yaml')):
        pairs.append((f, os.path.join(share, os.path.relpath(f, src))))
    for f in glob.glob(os.path.join(src, 'launch', '*.launch.py')):
        pairs.append((f, os.path.join(share, os.path.relpath(f, src))))
    pkg = os.path.join(src, 'sar_mission')
    for f in glob.glob(os.path.join(pkg, '**', '*.py'), recursive=True):
        pairs.append((f, os.path.join(lib, os.path.relpath(f, pkg)) if lib else None))
    out = []
    for a, b in pairs:
        if b is None or not os.path.exists(b):
            out.append((os.path.relpath(a, src), 'not in the build'))
        elif open(a, 'rb').read() != open(b, 'rb').read():
            out.append((os.path.relpath(a, src), 'differs from the build'))
    return out


def launch_args(share):
    """Argument names car.launch.py declares (from the installed copy: that is what will run)."""
    try:
        text = open(os.path.join(share, 'launch', 'car.launch.py')).read()
    except OSError:
        return None
    return set(re.findall(r"DeclareLaunchArgument\(\s*'(\w+)'", text))


def check_args(args, share):
    """Problems with the launch arguments: unknown names, a zed_profile with no file."""
    known = launch_args(share)
    bad = []
    for a in args:
        if ':=' not in a:
            bad.append('"%s" is not a name:=value launch argument' % a)
            continue
        k, v = a.split(':=', 1)
        if known is not None and k not in known:
            bad.append('%s:= is not an argument of this build\'s car.launch.py (it would be ignored). '
                       'Known: %s' % (k, ', '.join(sorted(known))))
        if k == 'zed_profile' and v not in ('', 'default'):
            have = sorted(os.path.basename(p)[:-5] for p in glob.glob(os.path.join(share, 'config', 'zed_profiles', '*.yaml')))
            if v not in have:
                bad.append('zed_profile %s is not in this build (have: %s)' % (v, ', '.join(have) or 'none'))
    return bad


HINTS = {'gnome-control-c':   'the Settings window: close it',
         'whoopsie': 'the crash reporter: sudo systemctl mask --now whoopsie',
         'joy_node': 'the controller is probably off: turn it on (joy_node spins without it)'}


def processes(sample=1.0):
    """[(pid, name, command line, % of one core over `sample` s)] from /proc (Linux), or None."""
    import time
    if not os.path.isdir('/proc/self'):
        return None

    def ticks():
        out = {}
        for d in os.listdir('/proc'):
            if not d.isdigit():
                continue
            try:
                st = open('/proc/%s/stat' % d).read()
                name = st[st.index('(') + 1:st.rindex(')')]
                f = st[st.rindex(')') + 2:].split()
                cmd = open('/proc/%s/cmdline' % d, 'rb').read().replace(b'\0', b' ').decode('utf-8', 'replace').strip()
                out[int(d)] = (name, cmd, int(f[11]) + int(f[12]))
            except (OSError, ValueError, IndexError):
                continue
        return out
    a = ticks()
    time.sleep(sample)
    b = ticks()
    hz = float(os.sysconf('SC_CLK_TCK')) if hasattr(os, 'sysconf') else 100.0
    return [(pid, name, cmd, 100.0 * (t - a[pid][2]) / hz / sample if pid in a else 0.0)
            for pid, (name, cmd, t) in b.items()]


def system_warnings(args, procs, devices, me=None):
    """Warnings only (never stop a run). procs: processes() output or None; devices: /dev/ttyACM* found."""
    w = []
    if any(a.replace(' ', '') == 'region_threads:=0' for a in args):
        w.append('region_threads:=0: the card detector runs without its worker threads (10 Dec: 0.84 vs 0.94 '
                 'frames/s, blue star seen 14 vs 46 times). Leave it out unless you are testing that')
    if procs is None:
        return w
    procs = [p for p in procs if p[0] != me and 'preflight' not in p[2]]
    for pid, name, cmd, cpu in sorted(procs, key=lambda p: -p[3]):
        if cpu >= 40.0 and 'sar_mission' not in cmd:        # a mission still running: its own warning below
            hint = next((h for k, h in HINTS.items() if name.startswith(k)), 'nothing should be busy before the run')
            w.append('%s (pid %d) is using %.0f%% of a core: %s' % (name, pid, cpu, hint))
    # "not running": the name nowhere in any command line (however it was started); "twice": count the
    # agent program itself / the car_control launches, not the ros2 wrappers around them
    if not any('micro_ros_agent' in p[2] or 'micro-ros-agent' in p[2] for p in procs):
        w.append('remote_control (micro_ros_agent) is not running: the car will not drive. Start it, then reset the Arduino')
    else:
        agents = [p for p in procs if p[1] in ('micro_ros_agent', 'micro-ros-agent')]
        if len(agents) > 1:
            w.append('remote_control (micro_ros_agent) is running %d times (pid %s): they fight over the Arduino. '
                     'Stop them all, start one, reset the Arduino' % (len(agents), ', '.join(str(p[0]) for p in agents)))
    if not any('car_control' in p[2] for p in procs):
        w.append('car_control is not running: the car will not drive (ros2 launch car_control car_control.launch.py)')
    else:
        cc = [p for p in procs if p[1] == 'ros2' and ' launch car_control' in p[2]]
        if len(cc) > 1:
            w.append('car_control is running %d times (pid %s): stop the extra ones'
                     % (len(cc), ', '.join(str(p[0]) for p in cc)))
    if not devices:
        w.append('no Arduino USB port (/dev/ttyACM*): replug the Arduino cable')
    old = [p for p in procs if p[1] == 'ros2' and ' launch sar_mission' in p[2]]
    if old:
        w.append('a mission is still running (pid %s): stop it first (Ctrl+C, or pkill -INT -f "ros2 launch sar_mission")'
                 % ', '.join(str(p[0]) for p in old[:3]))
    return w


def main(argv):
    src, share, lib = pkg_dirs()
    head, local = version()
    print('Code on this car: %s' % (head or '(unknown: %s is not a git repo?)' % REPO))
    if local:
        print('  local changes, not committed: %s' % ', '.join(l.split()[-1] for l in local))
    stop = check_args(argv, share)
    cards = glob.glob(os.path.join(share, 'cards', '*.png')) + glob.glob(os.path.join(share, 'cards', '*.jpg'))
    if not cards:
        stop.append('no reference cards in %s/cards: the card detector would read nothing' % share)
    ask = []
    if os.path.isdir(src) and os.path.isdir(share):
        mm = build_mismatches(src, share, lib)
        if mm:
            ask.append('the build is not the code in %s (%d files): %s%s\n     fix: cp -r %s ~/ros2_ws/src/ && '
                       'cd ~/ros2_ws && colcon build --packages-select sar_mission'
                       % (REPO, len(mm), ', '.join('%s (%s)' % m for m in mm[:4]), ' ...' if len(mm) > 4 else '', src))
    try:
        warn = system_warnings(argv, processes(), glob.glob('/dev/ttyACM*'), me=os.getpid())
    except Exception as e:                    # a broken check must never get in the way of a run
        warn = ['(the extra checks failed: %s)' % e]
    for s in stop:
        print('!! STOP: %s' % s)
    for s in ask:
        print('!  %s' % s)
    for s in warn:
        print('!  WARNING: %s' % s)
    if stop:
        return 2
    if ask:
        return 1
    print('Preflight OK: build matches the repo, arguments known%s.' % (
        ' (read the warnings above)' if warn else ''))
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
