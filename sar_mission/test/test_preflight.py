"""tools/preflight.py: the checks start_run.sh makes before a run (9 Dec: the car ran older code than we
thought, and two launch settings silently did nothing)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'tools'))
import preflight  # noqa: E402

LAUNCH = """
        DeclareLaunchArgument('start_corner', default_value='auto'),
        DeclareLaunchArgument('zed_profile', default_value='default',
        DeclareLaunchArgument('region_threads', default_value='',
"""


def _tree(tmp, launch=LAUNCH, profiles=('lite',)):
    src = tmp / 'repo' / 'sar_mission'
    share = tmp / 'ws' / 'install' / 'sar_mission' / 'share' / 'sar_mission'
    lib = tmp / 'ws' / 'install' / 'sar_mission' / 'lib' / 'python3.8' / 'site-packages' / 'sar_mission'
    for base in (src, share):
        (base / 'launch').mkdir(parents=True)
        (base / 'launch' / 'car.launch.py').write_text(launch)
        (base / 'config' / 'zed_profiles').mkdir(parents=True)
        (base / 'config' / 'car.yaml').write_text('a: 1\n')
        for p in profiles:
            (base / 'config' / 'zed_profiles' / (p + '.yaml')).write_text('x: 1\n')
    (src / 'sar_mission' / 'nodes').mkdir(parents=True)
    (src / 'sar_mission' / 'nodes' / 'board_detector.py').write_text('print(1)\n')
    (lib / 'nodes').mkdir(parents=True)
    (lib / 'nodes' / 'board_detector.py').write_text('print(1)\n')
    return str(src), str(share), str(lib)


def test_unknown_argument_and_missing_profile_are_caught(tmp_path):
    src, share, lib = _tree(tmp_path)
    assert preflight.check_args(['zed_profile:=lite', 'region_threads:=0'], share) == []
    bad = preflight.check_args(['zed_profile:=lite_ultra', 'regon_threads:=0'], share)
    assert any('lite_ultra' in b for b in bad)
    assert any('regon_threads' in b for b in bad)


def test_old_build_is_caught(tmp_path):
    src, share, lib = _tree(tmp_path)
    assert preflight.build_mismatches(src, share, lib) == []
    # pulled + edited in the repo, but not copied and rebuilt
    with open(os.path.join(src, 'sar_mission', 'nodes', 'board_detector.py'), 'w') as f:
        f.write('print(2)\n')
    os.makedirs(os.path.join(src, 'config', 'zed_profiles'), exist_ok=True)
    with open(os.path.join(src, 'config', 'zed_profiles', 'lite_ultra.yaml'), 'w') as f:
        f.write('y: 1\n')
    mm = dict(preflight.build_mismatches(src, share, lib))
    assert mm[os.path.join('sar_mission', 'nodes', 'board_detector.py')] == 'differs from the build'
    assert mm[os.path.join('config', 'zed_profiles', 'lite_ultra.yaml')] == 'not in the build'


def test_real_launch_file_arguments_are_read():
    share = os.path.join(os.path.dirname(__file__), '..')
    known = preflight.launch_args(share)
    assert {'zed_profile', 'region_threads', 'start_corner', 'manual', 'test_mode'} <= known
