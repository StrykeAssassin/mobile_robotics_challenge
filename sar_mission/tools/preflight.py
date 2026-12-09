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
    for s in stop:
        print('!! STOP: %s' % s)
    for s in ask:
        print('!  %s' % s)
    if stop:
        return 2
    if ask:
        return 1
    print('Preflight OK: build matches the repo, arguments known.')
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
