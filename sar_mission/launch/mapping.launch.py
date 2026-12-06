"""Auto-mapping run: ZED + RTAB-Map (Tutorial 4 settings) + depth_scan + auto_mapper.

Bring-up (W3 manual order), each in its own terminal on the car:
  1. remote_control                                   (then reset the Arduino)
  2. ros2 launch car_control car_control.launch.py
  3. ros2 launch sar_mission mapping.launch.py start_corner:=SW
     (starts the ZED and RTAB-Map too; add zed:=false / rtabmap:=false if you start them yourself)
  4. Hand the car over to autonomous control on the remote.
When it logs MAPPING RUN FINISHED: Ctrl+C this launch (RTAB-Map saves ~/.ros/rtabmap.db), then
copy the database straight away, because the next RTAB-Map start deletes it.

Arguments:
  start_corner:=SW|SE|NE|NW   which taped start mark the car starts on (squared to the edge)
  start_heading:=cw|edge      cw (default): facing along the wall going clockwise round the court
                              (SW/yellow: facing north, the west wall on the car's LEFT); the loop goes
                              clockwise so every corner is a right turn. edge: along the long wall
  zed:=true|false             start the ZED wrapper here (zed_camera.launch.py camera_model:=zed2)
  rtabmap:=true|false         start RTAB-Map here with the Tutorial 4 arguments
  rtabmap_viz:=true|false     RTAB-Map's own GUI (heavy on the Jetson; use rviz on the laptop instead)
  bag:=true|false             record a small rosbag (odom, IMU, TF, scan, maps) to ~/bags/mapping_run_<MMDD_HHMMSS>
  bag_images:=true|false      also record JPEG colour images (~2-4 MB/s; check free disk space)
  drive:=true|false           false = everything except auto_mapper (drive by hand with the remote)
  rtabmap_extra:="..."        extra RTAB-Map parameters (default: depth up to 4 m + ray tracing);
                              rtabmap_extra:="" gives exactly the Tutorial 4 settings
"""
import os
import time

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription, SetEnvironmentVariable, TimerAction
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

# Small topics only: raw ZED images are ~55 MB/s (about 100 GB for a 30 min run) and would fill
# the Jetson's disk. bag_images:=true adds the JPEG-compressed colour image (~2-4 MB/s).
BAG_TOPICS = ['/zed/zed_node/odom', '/zed/zed_node/imu/data', '/zed/zed_node/rgb/camera_info', '/tf',
              '/tf_static', '/sar/scan', '/sar/floor', '/sar/grid', '/sar/path', '/sar/mapper_status',
              '/cmd_vel', '/map', '/rtabmap/mapGraph', '/rtabmap/info', '/sar/odom', '/sar/tracking_ok',
              '/sar/loc_status', '/micro_ros_arduino_subscriber']
IMAGE_TOPICS = ['/zed/zed_node/rgb/image_rect_color/compressed']
RTAB_EXTRA = '--Grid/RangeMax 4.0 --Grid/RayTracing true'


def generate_launch_description():
    share = get_package_share_directory('sar_mission')
    # car.yaml first (camera, floor, arena, car, depth_scan: one place for them), then mapping.yaml
    params = [os.path.join(share, 'config', 'car.yaml'), os.path.join(share, 'config', 'mapping.yaml')]
    over = params + [{'start_corner': LaunchConfiguration('start_corner'),
                      'start_heading': LaunchConfiguration('start_heading'),
                      'course_file': os.path.join(share, 'config', 'course_squash.yaml')}]
    # the mapper runs on the localizer's guarded odometry (ZED tracking jumps removed)
    guarded = over + [{'odom_topic': '/sar/odom', 'odom_frame': 'sar_map'}]
    stamp = time.strftime('%m%d_%H%M%S')   # a new bag folder every run: ros2 bag refuses an existing one
    # numpy's OpenBLAS starts a thread per core and spins them on every small matrix op: 4 Dec on the
    # Jetson, depth_scan used 155% CPU for ~5 scans/s; one thread each brought it to 55% and the scan to 6/s
    single_thread = [SetEnvironmentVariable(n, '1') for n in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')]
    actions = single_thread + [
        DeclareLaunchArgument('start_corner', default_value='SW'),
        # cw: the car faces along the wall going clockwise (SW mark: facing north along the west wall),
        # because the loop goes clockwise (all right turns). edge: the old way (along the long wall)
        DeclareLaunchArgument('start_heading', default_value='cw'),
        DeclareLaunchArgument('zed', default_value='true'),
        DeclareLaunchArgument('rtabmap', default_value='true'),
        DeclareLaunchArgument('rtabmap_viz', default_value='false'),
        DeclareLaunchArgument('bag', default_value='true'),
        DeclareLaunchArgument('bag_images', default_value='false'),
        DeclareLaunchArgument('drive', default_value='true'),
        # Extra RTAB-Map parameters on top of Tutorial 4's: only trust depth up to 4 m (ZED depth
        # gets noisy further out and smears obstacle edges) and ray-trace free space.
        DeclareLaunchArgument('rtabmap_extra', default_value=RTAB_EXTRA),
        Node(package='sar_mission', executable='depth_scan', parameters=over, output='screen'),
        # give the ZED and RTAB-Map time to initialise (IMU, first keyframe) before the car moves
        TimerAction(period=15.0, actions=[
            Node(package='sar_mission', executable='auto_mapper', parameters=guarded, output='screen',
                 condition=IfCondition(LaunchConfiguration('drive')))]),
        Node(package='sar_mission', executable='localizer', parameters=over + [{'prior_map': '', 'odom_guard': True}],
             output='screen'),
        # bag_qos.yaml: record the best-effort /sar/scan and /sar/odom (else 0 messages, as on 2 Dec)
        ExecuteProcess(cmd=['ros2', 'bag', 'record', '-o',
                            os.path.expanduser('~/bags/mapping_run_' + stamp),
                            '--qos-profile-overrides-path', os.path.join(share, 'config', 'bag_qos.yaml')]
                       + BAG_TOPICS,
                       output='screen', condition=IfCondition(LaunchConfiguration('bag'))),
        ExecuteProcess(cmd=['ros2', 'bag', 'record', '-o',
                            os.path.expanduser('~/bags/mapping_images_' + stamp)] + IMAGE_TOPICS,
                       output='screen', condition=IfCondition(LaunchConfiguration('bag_images'))),
    ]
    try:
        zed = get_package_share_directory('zed_wrapper')
        actions.append(IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(zed, 'launch', 'zed_camera.launch.py')),
            # zed_override.yaml: images at 640 x 360 as in car.launch.py (less CPU: 3 Dec the Jetson was at
            # load 11 and the depth scan dropped out)
            launch_arguments={'camera_model': 'zed2',
                              'ros_params_override_path': os.path.join(share, 'config', 'zed_override.yaml')}.items(),
            condition=IfCondition(LaunchConfiguration('zed'))))
        # Tutorial 4's RTAB-Map command, as a delayed include (after the ZED is up)
        actions.append(TimerAction(period=8.0, actions=[IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(zed, 'launch', 'rtabmap.launch.py')),
            launch_arguments={
                'rtabmap_args': ['--delete_db_on_start ', LaunchConfiguration('rtabmap_extra')],
                'rgb_topic': '/zed/zed_node/rgb/image_rect_color',
                'depth_topic': '/zed/zed_node/depth/depth_registered',
                'camera_info_topic': '/zed/zed_node/rgb/camera_info',
                'odom_topic': '/zed/zed_node/odom',
                'visual_odometry': 'false',
                'frame_id': 'zed_camera_link',
                'approx_sync': 'true',
                'wait_imu_to_init': 'true',
                'rgbd_sync': 'true',
                'approx_rgbd_sync': 'true',
                'imu_topic': '/zed/zed_node/imu/data',
                'qos': '0',
                'rviz': 'false',
                'rtabmapviz': LaunchConfiguration('rtabmap_viz'),
            }.items(),
            condition=IfCondition(LaunchConfiguration('rtabmap')))]))
    except Exception:   # noqa: BLE001 - zed_wrapper not installed (laptop): start the ZED/RTAB-Map yourself
        pass
    return LaunchDescription(actions)
