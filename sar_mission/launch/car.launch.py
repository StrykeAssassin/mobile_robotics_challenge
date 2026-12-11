"""The mission on the real car (Jetson, Foxy). Bring-up order from the W3 manual first:

  Terminal 1: remote_control                       (then reset the Arduino)
  Terminal 2: ros2 launch car_control car_control.launch.py
  Terminal 3: ros2 launch zed_wrapper zed_camera.launch.py camera_model:=zed2   (or launch_zed:=true)
  Terminal 4: ros2 launch sar_mission car.launch.py start_corner:=SW
  Then press O on the remote to hand over to autonomous mode; the mission clock starts when the car moves.

Useful switches:
  detector:=false   run without the YOLO node (e.g. obstacle tests only)
  mission:=false    everything except mission_manager (publish /sar/route yourself for tests)
  end_at:=13:30     the run is over by this clock time (stops 30 s before; timers fitted at the first move)
  exit_colour:=red  always leave by this zone (start / yellow / blue / green / red), whatever the stars say
  run_minutes:=6    a mission of 6 minutes (any N >= 3): search until N-2 min, leave by N-1.5, stop at N
  test_mode:=true   short practice run: same code, but the search ends at 40 s, the exit is forced at
                    60 s and the car stops at 90 s after it first moves (the real run caps at 590 s)
  odom_guard:=false raw ZED odometry, no jump removal (the localizer node is then not started)
  bag:=false        don't record (default: a small rosbag to ~/bags/mission_<MMDD_HHMMSS>, no images)
  manual:=true      hand-driving run (MANUAL_DRIVE.md): sensors, localizer and detector run and are recorded,
                    nothing plans or drives (no mission_manager, path_planner, local_driver); the bag goes to
                    ~/bags/manual_<MMDD_HHMMSS>. Every bag also records what reaches the Arduino
                    (micro_ros_arduino_subscriber): analyse with tools/manual_drive_report.py

  start_corner:=yellow  the start zone's colour also works (corner_colours in the course file)
  start_corner:=auto    (known-map mode) the localizer finds the corner on the map before the car moves;
                        the mission waits for it, then drives that corner's search route

Known-map mode (KNOWN_MAP.md): the fixed obstacles from the course file (config/course_squash.yaml,
from the 1 Dec scan), or a saved map:
  ros2 launch sar_mission car.launch.py start_corner:=yellow prior_map:=course
  ros2 launch sar_mission car.launch.py start_corner:=NE \
      prior_map:=~/maps/merged_day1.yaml course_file:=~/maps/course_measurements.yaml
  This adds the localizer (scan-to-map) and map_diff (new-object finder) nodes and switches every
  node to the corrected frame sar_map / topic /sar/odom. Leave prior_map empty for the old behaviour.
"""
import os
import time

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription, SetEnvironmentVariable, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


# Small topics only (no images): enough to replay what the car saw and did (tools/bag_report.py)
BAG_TOPICS = ['/zed/zed_node/odom', '/zed/zed_node/imu/data', '/tf', '/tf_static', '/sar/scan', '/sar/floor',
              '/sar/grid', '/sar/path', '/sar/route', '/sar/state', '/sar/driver_status', '/sar/targets',
              '/sar/detections', '/sar/exit', '/cmd_vel', '/sar/odom', '/sar/tracking_ok', '/sar/loc_status',
              '/micro_ros_arduino_subscriber',     # steering*1000 + throttle actually sent to the car
              '/joy', '/sar/start_corner', '/sar/mat_points']        # 7 Dec: was O pressed when car_control stopped driving?


def _corner(name, course):
    """start_corner:=SW|SE|NE|NW, or the start zone's colour (start_corner:=yellow) looked up in the
    course file's corner_colours."""
    if name.upper() in ('SW', 'SE', 'NE', 'NW', 'AUTO'):
        return name.upper()
    from sar_mission.core.course import corner_for, load_course
    c = corner_for(name, load_course(course) if course else None)
    print('[car.launch] start_corner %s = %s' % (name, c))
    return c


def _nodes(context):
    share = get_package_share_directory('sar_mission')
    params = os.path.join(share, 'config', 'car.yaml')
    prior = os.path.expanduser(LaunchConfiguration('prior_map').perform(context))
    course = os.path.expanduser(LaunchConfiguration('course_file').perform(context))
    if course == 'squash':
        course = os.path.join(share, 'config', 'course_squash.yaml')
    corner = _corner(LaunchConfiguration('start_corner').perform(context), course)
    over = {'start_corner': corner, 'course_file': course}
    if LaunchConfiguration('test_mode').perform(context).lower() in ('true', '1', 'yes'):
        # practice run with a hard time cap (seconds from the first move): search, exit, stop
        over.update({'lanes_end': 30.0, 'ring_end': 40.0, 'forced_exit': 60.0, 'estop': 90.0})
    elif LaunchConfiguration('run_minutes').perform(context).strip() or \
            LaunchConfiguration('slot_mode').perform(context).lower() in ('true', '1', 'yes'):
        # 11 Dec: the court time is 15 min with the setup, so a run drives ~6 min. Search until 2 min before
        # the end, leave 1:30 before it, stop at the end. Simulated (6 seeds x 4 corners, 6 min): leaving
        # at 4:30 instead of 5:00 gave 13 exits of 24 instead of 9, and a higher score in every corner
        # (SW 72 -> 84, SE 78 -> 80, NE 80 -> 83, NW 66 -> 71). slot_mode:=true = run_minutes:=6
        rm = LaunchConfiguration('run_minutes').perform(context).strip() or '6'
        end = 60.0 * float(rm)
        if end < 180.0:
            raise RuntimeError('run_minutes:=%s is too short (3 at least)' % rm)
        over.update({'lanes_end': min(120.0, end - 120.0), 'ring_end': end - 120.0,
                     'forced_exit': end - 90.0, 'estop': end})
        print('[car.launch] RUN %s min: search until %.0f s, leave by %.0f s, stop at %.0f s'
              % (rm, end - 120.0, end - 90.0, end))
    ea = LaunchConfiguration('end_at').perform(context).strip()
    if ea:
        # 11 Dec: end_at:=13:30: the car must be in the exit zone and stopped by this clock time. The timers
        # are fitted when the car first moves (mission_manager): stop end_margin (30 s) before it, leave
        # 90 s before the stop, search until 120 s before it. Uses this computer's clock: check it below
        import datetime as _dt
        try:
            t = ea.lower().rstrip('h').replace('.', ':').replace('h', ':')
            if ':' not in t and t.isdigit() and len(t) in (3, 4):      # 1330 / 1330H
                t = t[:-2] + ':' + t[-2:]
            hh, mm = [int(v) for v in t.split(':')[:2]]
        except ValueError:
            raise RuntimeError('end_at:=%s: give the time as HH:MM, e.g. end_at:=13:30' % ea)
        nowdt = _dt.datetime.now()
        end = nowdt.replace(hour=hh, minute=mm, second=0, microsecond=0)
        left = (end - nowdt).total_seconds()
        if left < 240.0:
            raise RuntimeError('end_at:=%s is only %.0f s from now (this computer says %s): at least 4 min'
                               % (ea, left, nowdt.strftime('%H:%M:%S')))
        over['end_at'] = float(end.timestamp())
        print('[car.launch] END AT %s: this computer\'s clock says %s (CHECK it against your watch), %.0f min left; '
              'the car stops at %s' % (end.strftime('%H:%M'), nowdt.strftime('%H:%M:%S'), left / 60.0,
                                       (end - _dt.timedelta(seconds=30)).strftime('%H:%M:%S')))
    known = bool(prior)
    if corner == 'AUTO' and not known:
        print('[car.launch] start_corner:=auto needs the map (prior_map:=course): using SW')
        corner = 'SW'
        over['start_corner'] = corner
    if prior == 'course' and not course:
        raise RuntimeError('prior_map:=course needs a course_file')
    guard = LaunchConfiguration('odom_guard').perform(context).lower() in ('true', '1', 'yes')
    if known:
        over.update({'prior_map': prior})
    if known or guard:
        # every node runs on the localizer's corrected odometry: ZED jumps out (+ map correction)
        over.update({'odom_topic': '/sar/odom', 'odom_frame': 'sar_map'})
    # 10 Dec: run modes for the last test day. cards:=false = a driving rehearsal with no cards on the course;
    # people:=true = people on the court. Each loads a file from config/modes after car.yaml.
    cards = LaunchConfiguration('cards').perform(context).lower() in ('true', '1', 'yes')
    people = LaunchConfiguration('people').perform(context).lower() in ('true', '1', 'yes')
    modes = []
    if not cards:
        modes.append(os.path.join(share, 'config', 'modes', 'no_cards.yaml'))
    if people:
        modes.append(os.path.join(share, 'config', 'modes', 'people.yaml'))
    ex = LaunchConfiguration('exit_colour').perform(context).strip().lower()
    if ex:
        if ex not in ('start', 'yellow', 'blue', 'green', 'red'):
            raise RuntimeError('exit_colour:=%s: use start, yellow, blue, green or red' % ex)
        over['no_colour_exit'] = ex          # used when no SAFE card gave a star colour
        over['exit_force'] = ex              # 11 Dec: and it wins over the stars: always this exit
    print('[car.launch] MODE: cards %s, people %s%s' % ('ON the course' if cards else 'NONE (driving rehearsal)',
                                                      'ON the court' if people else 'none',
                                                      ', exit %s' % ex if ex else ''))
    base = [params] + modes
    p = base + [over]
    det = LaunchConfiguration('detector').perform(context).lower() in ('true', '1', 'yes')
    mis = LaunchConfiguration('mission').perform(context).lower() in ('true', '1', 'yes')
    manual = LaunchConfiguration('manual').perform(context).lower() in ('true', '1', 'yes')
    ds = {'start_corner': corner}
    ps = LaunchConfiguration('pixel_step').perform(context).strip()
    if ps:
        ds['pixel_step'] = int(ps)
    nodes = [Node(package='sar_mission', executable='depth_scan', parameters=base + [ds],
                  output='both')]
    if known or guard:
        nodes.append(Node(package='sar_mission', executable='localizer',
                          parameters=base + [{'start_corner': corner, 'course_file': course, 'prior_map': prior,
                                               'odom_guard': guard}],
                          output='both'))
    if known and not people:
        nodes.append(Node(package='sar_mission', executable='map_diff', parameters=p, output='both'))
    elif known:
        print('[car.launch] people:=true: map_diff left out (people\'s legs look like new card-sized objects)')
    if det:
        bd = {}
        rt = LaunchConfiguration('region_threads').perform(context).strip()
        if rt:
            bd['region_threads'] = int(rt)   # 9 Dec: compare 2 vs 0 worker threads without editing car.yaml
        # 9 Dec: with cards being read the CPU sat at 570-590% and the depth scan fell to 4.0-4.5/s (5-6 on
        # 8 Dec). The detector runs at a lower priority (nice): spare CPU still goes to it, but the depth scan,
        # localizer and driver are served first. detector_nice:=0 = same priority as the rest.
        nice = LaunchConfiguration('detector_nice').perform(context).strip()
        pre = 'nice -n %d' % int(nice) if nice and int(nice) > 0 else None
        nodes.append(Node(package='sar_mission', executable='board_detector', parameters=p + [bd], output='both',
                          prefix=pre))
    else:
        print('[car.launch] !! detector:=false: board_detector is NOT started, no card can be read this run')
    for exe in ('target_tracker', 'exit_detector') + (() if manual else ('path_planner', 'local_driver')):
        nodes.append(Node(package='sar_mission', executable=exe, parameters=p, output='both'))
    if manual:
        print('[car.launch] manual:=true: nothing drives; steer with the remote (do not press O)')
    elif mis:
        nodes.append(Node(package='sar_mission', executable='mission_manager', parameters=p, output='both'))
    return nodes


_RUN = {}


def _run_name(context):
    """mission_<MMDD_HHMMSS> or manual_<...>: the bag folder, and the run's folder in ~/run_logs."""
    if 'name' not in _RUN:
        manual = LaunchConfiguration('manual').perform(context).lower() in ('true', '1', 'yes')
        _RUN['name'] = ('manual_' if manual else 'mission_') + time.strftime('%m%d_%H%M%S')
    return _RUN['name']


def _bag(context):
    if LaunchConfiguration('bag').perform(context).lower() not in ('true', '1', 'yes'):
        return []
    # a new folder every run (ros2 bag refuses an existing one): ~/bags/mission_<MMDD_HHMMSS>
    # bag_qos.yaml: record /sar/scan best effort, as it is published (2 Dec: 0 scans recorded)
    name = _run_name(context)
    return [ExecuteProcess(cmd=['ros2', 'bag', 'record', '-o', os.path.expanduser('~/bags/' + name),
                                '--qos-profile-overrides-path',
                                os.path.join(get_package_share_directory('sar_mission'), 'config', 'bag_qos.yaml')]
                           + BAG_TOPICS, output='both')]


def _extras(context):
    """8 Dec: the run's folder ~/run_logs/<run name>/ with the settings it ran with, the Jetson load every
    second (tools/jetson_monitor.py) and a colour + depth frame every frames_period s (run_recorder),
    so later runs can be compared and the camera side tuned offline. tools/run_report.py sums it up."""
    import shutil
    import subprocess
    run_dir = os.path.expanduser(os.path.join('~/run_logs', _run_name(context)))
    sdir = os.path.join(run_dir, 'settings')
    os.makedirs(sdir, exist_ok=True)
    share = get_package_share_directory('sar_mission')
    for f in ('car.yaml', 'course_squash.yaml'):
        try:
            shutil.copy2(os.path.join(share, 'config', f), sdir)
        except OSError:
            pass
    for m, on in (('no_cards.yaml', LaunchConfiguration('cards').perform(context).lower() not in ('true', '1', 'yes')),
                  ('people.yaml', LaunchConfiguration('people').perform(context).lower() in ('true', '1', 'yes'))):
        if on:
            try:
                shutil.copy2(os.path.join(share, 'config', 'modes', m), os.path.join(sdir, 'mode_' + m))
            except OSError:
                pass
    try:
        shutil.copy2(_zed_override(context), os.path.join(sdir, 'zed_override.yaml'))   # the one this run used
    except OSError:
        pass
    with open(os.path.join(sdir, 'launch_args.txt'), 'w') as f:
        for k in ('start_corner', 'detector', 'mission', 'manual', 'prior_map', 'course_file', 'bag', 'monitor',
                  'frames', 'frames_period', 'launch_zed', 'zed_profile', 'pixel_step', 'region_threads', 'detector_nice',
                  'cards', 'people', 'exit_colour', 'test_mode', 'slot_mode', 'run_minutes', 'end_at'):
            f.write('%s: %s\n' % (k, LaunchConfiguration(k).perform(context)))
    repo = os.path.expanduser('~/mobile_robotics_challenge')
    try:
        g = subprocess.run(['bash', '-c', 'cd %s && git log -1 --format="%%h %%s" && git status --short' % repo],
                           capture_output=True, text=True, timeout=5).stdout
        open(os.path.join(sdir, 'git.txt'), 'w').write(g)
    except (OSError, subprocess.SubprocessError):
        pass
    out = []
    if LaunchConfiguration('monitor').perform(context).lower() in ('true', '1', 'yes'):
        out.append(ExecuteProcess(cmd=['python3', os.path.join(share, 'tools', 'jetson_monitor.py'), '--out', run_dir],
                                  output='log', sigterm_timeout='5', sigkill_timeout='5'))
    if LaunchConfiguration('frames').perform(context).lower() in ('true', '1', 'yes'):
        out.append(Node(package='sar_mission', executable='run_recorder', output='both',
                        parameters=[{'out_dir': os.path.join(run_dir, 'frames'),
                                     'period': float(LaunchConfiguration('frames_period').perform(context))}]))
    print('[car.launch] run folder: %s' % run_dir)
    return out


def generate_launch_description():
    # numpy's OpenBLAS starts a thread per core and spins them on every small matrix op: 4 Dec on the
    # Jetson, depth_scan used 155% CPU for ~5 scans/s; one thread each brought it to 55% and the scan to 6/s
    single_thread = [SetEnvironmentVariable(n, '1') for n in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')]
    items = single_thread + [
        DeclareLaunchArgument('start_corner', default_value='auto'),
        DeclareLaunchArgument('detector', default_value='true'),
        DeclareLaunchArgument('mission', default_value='true'),
        DeclareLaunchArgument('launch_zed', default_value='false'),
        DeclareLaunchArgument('prior_map', default_value='', description='saved course map .yaml (known-map mode)'),
        DeclareLaunchArgument('course_file', default_value='squash',
                              description='course yaml (squash = config/course_squash.yaml: corner colours, exits, '
                                          'fixed obstacles); empty = none'),
        DeclareLaunchArgument('odom_guard', default_value='true',
                              description='remove ZED tracking jumps (localizer node); false = raw ZED odometry'),
        DeclareLaunchArgument('test_mode', default_value='false', description='short run: car stops 90 s after it first moves'),
        DeclareLaunchArgument('slot_mode', default_value='false',
                              description='6 min mission (= run_minutes:=6): search to 4:00, exit by 4:30, stop at 6:00'),
        DeclareLaunchArgument('end_at', default_value='',
                              description='clock time HH:MM the run must be over by (stops 30 s before it)'),
        DeclareLaunchArgument('run_minutes', default_value='',
                              description='mission of N minutes: search until N-2, exit by N-1.5, stop at N'),
        DeclareLaunchArgument('bag', default_value='true', description='record a small rosbag of the run'),
        DeclareLaunchArgument('monitor', default_value='true',
                              description='log the Jetson load every second to ~/run_logs/<run>/jetson.csv'),
        DeclareLaunchArgument('frames', default_value='true',
                              description='save a colour + depth frame every frames_period s to ~/run_logs/<run>/frames'),
        DeclareLaunchArgument('frames_period', default_value='1.0'),
        DeclareLaunchArgument('zed_profile', default_value='default',
                              description='camera settings: default (zed_override.yaml) or a file in config/zed_profiles: '
                                          'lite, lite_ultra, quality, ultra, pub_full, light, quality_full'),
        DeclareLaunchArgument('region_threads', default_value='',
                              description='card detector worker threads for this run (empty = car.yaml, 2; 0 = off)'),
        DeclareLaunchArgument('cards', default_value='true',
                              description='cards on the course; false = driving rehearsal (config/modes/no_cards.yaml)'),
        DeclareLaunchArgument('people', default_value='false',
                              description='people on the court (config/modes/people.yaml, no map_diff)'),
        DeclareLaunchArgument('exit_colour', default_value='',
                              description='always leave by this zone (start, yellow, blue, green, red), whatever the '
                                          'stars say (empty = the stars decide, else car.yaml no_colour_exit)'),
        DeclareLaunchArgument('detector_nice', default_value='10',
                              description='card detector CPU priority: nice value (0 = normal, 10 = after the '
                                          'depth scan / localizer / driver)'),
        DeclareLaunchArgument('pixel_step', default_value='',
                              description='depth scan pixel step for this run (empty = car.yaml, 4)'),
        DeclareLaunchArgument('manual', default_value='false',
                              description='hand-driving run: no planner/driver/mission; bag ~/bags/manual_<stamp>'),
        OpaqueFunction(function=_nodes),
        OpaqueFunction(function=_bag),
        OpaqueFunction(function=_extras),
    ]
    items.append(OpaqueFunction(function=_zed))
    return LaunchDescription(items)


def _zed_override(context):
    """zed_override.yaml, or config/zed_profiles/<zed_profile>.yaml (8 Dec: try camera settings per run)."""
    share = get_package_share_directory('sar_mission')
    prof = LaunchConfiguration('zed_profile').perform(context).strip()
    if prof and prof != 'default':
        path = os.path.join(share, 'config', 'zed_profiles', prof + '.yaml')
        if os.path.exists(path):
            return path
        # 9 Dec: this used to fall back to zed_override.yaml quietly (lite_ultra was not on the car)
        raise RuntimeError('zed_profile %s is not in this build (config/zed_profiles): pull, cp -r to '
                           '~/ros2_ws/src and colcon build, or pick another profile' % prof)
    return os.path.join(share, 'config', 'zed_override.yaml')


def _zed(context):
    if LaunchConfiguration('launch_zed').perform(context).lower() not in ('true', '1', 'yes'):
        return []
    try:
        zed = get_package_share_directory('zed_wrapper')
    except Exception:   # noqa: BLE001 - zed_wrapper not installed (e.g. on the laptop)
        return []
    # zed_override.yaml: colour and depth images at 640 x 360 (2 Dec they came at 320 x 180, too
    # small to read a card beyond ~1.5 m). Check: ros2 param get /zed/zed_node general.pub_downscale_factor
    path = _zed_override(context)
    print('[car.launch] ZED settings: %s' % path)
    return [IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(zed, 'launch', 'zed_camera.launch.py')),
        launch_arguments={'camera_model': 'zed2', 'ros_params_override_path': path}.items())]
