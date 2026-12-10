"""preflight.py's 10 Dec warnings: what cost us runs that day. Warnings only: they never stop a run."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'tools'))
import preflight as P  # noqa: E402

AGENT = (101, 'micro_ros_agent', '/opt/micro_ros_agent serial --dev /dev/ttyACM0', 9.0)
AGENT_WRAPPER = (100, 'ros2', '/usr/bin/python3 /opt/ros/foxy/bin/ros2 run micro_ros_agent micro_ros_agent serial', 0.0)
CC = (200, 'ros2', '/usr/bin/python3 /opt/ros/foxy/bin/ros2 launch car_control car_control.launch.py', 0.5)
CC_NODE = (201, 'car_control_nod', '/home/nvidia/ros2_ws/install/car_control/lib/car_control/car_control_node', 8.0)
FINE = [AGENT_WRAPPER, AGENT, CC, CC_NODE, (300, 'bash', 'bash', 0.0)]


def test_a_ready_car_gives_no_warnings():
    assert P.system_warnings(['zed_profile:=lite'], FINE, ['/dev/ttyACM0']) == []


def test_what_cost_us_runs_on_10_dec():
    procs = FINE + [(400, 'gnome-control-c', '/usr/bin/gnome-control-center', 95.0), (401, 'whoopsie', 'whoopsie', 91.0),
                    (402, 'joy_node', '/opt/ros/foxy/lib/joy/joy_node', 80.0)]
    w = P.system_warnings(['region_threads:=0'], procs, ['/dev/ttyACM0'])
    text = ' '.join(w)
    assert len(w) == 4
    assert 'region_threads:=0' in text and 'Settings window' in text and 'mask --now whoopsie' in text
    assert 'controller is probably off' in text


def test_remote_control_twice_or_missing_and_no_arduino():
    w = ' '.join(P.system_warnings([], FINE + [(102, 'micro_ros_agent', '/opt/micro_ros_agent serial', 9.0)], []))
    assert 'running 2 times' in w and 'replug the Arduino' in w
    w = ' '.join(P.system_warnings([], [CC, CC_NODE], ['/dev/ttyACM0']))
    assert 'micro_ros_agent) is not running' in w


def test_a_mission_left_running():
    old = (500, 'ros2', '/usr/bin/python3 /opt/ros/foxy/bin/ros2 launch sar_mission car.launch.py', 2.0)
    node = (501, 'board_detector', '/home/nvidia/ros2_ws/install/sar_mission/lib/sar_mission/board_detector', 120.0)
    w = P.system_warnings([], FINE + [old, node], ['/dev/ttyACM0'])
    assert len(w) == 1 and 'still running' in w[0]


def test_not_on_linux_only_the_argument_check():
    assert P.system_warnings([], None, []) == []
