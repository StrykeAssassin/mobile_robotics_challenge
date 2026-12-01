# Car-side changes (not part of the ROS package)

These live on the car, outside this repo. They are kept here so they can be redone on a fresh car
or a reflashed Arduino. Changed 1 Dec 2026.

## 1. Arduino firmware: `firmware/carControlMicroROS/carControlMicroROS.ino`

The micro-ROS firmware that came on the car was never on the car's disk. The sketches in
`~/Arduino` (carControlROSNodevSunny, -Sunny2) are old ROS1 rosserial code and cannot talk to
`remote_control`. On 1 Dec the board was reflashed by mistake, so **this file is now the only
source of the car's firmware**.

What it does: a micro-ROS (Foxy) port of Sunny2. It subscribes to `micro_ros_arduino_subscriber`
(std_msgs/Int32, value = steering*1000 + throttle) as node `micro_ros_arduino_node`, with
steering on pin 6 and throttle on pin 10. Throttle: 100 = stop, max 105 forward, and <= 95 means
reverse (every reverse runs at 95; 93 pushed almost twice as hard as forward's 104), entered with a
double tap (100, 50, 100). Two fixes over Sunny2:
- the double tap re-arms after **any** forward command (> 100). Sunny2 only re-armed at 105, so
  after a normal 104 forward drive, reverse just braked.
- if no message arrives for 0.5 s, it goes to straight + 100 (stop).

Flash it from the car (stop `remote_control` first; the cable is on the EDBG port, ttyACM0):

    arduino --upload --board arduino:samd:arduino_zero_edbg --port /dev/ttyACM0 \
        ~/Arduino/carControlMicroROS/carControlMicroROS.ino

Then run `remote_control` and press reset once. You should see `session established`.
Needs `~/Arduino/libraries/micro_ros_arduino-2.0.5-foxy` (already on the car).

## 2. car_control: `~/ros2_ws/src/car_control/src/car_control_test.cpp`

`car_control.launch.py` runs `car_control_test`, which turns `/cmd_vel` into the Arduino value.
Its reverse throttles were 97 / 96 / 95, all above the Arduino's 93, so reverse never happened.
They're changed to 90 / 89 / 88 (the Arduino turns any reverse value into 95 anyway):

    sed -i 's/? 104 : 97;/? 104 : 90;/; s/? 104 : 96;/? 104 : 89;/; s/? 105 : 95;/? 105 : 88;/' car_control_test.cpp
    cd ~/ros2_ws && colcon build --packages-select car_control

The original is kept as `car_control_test.cpp.orig`.

Steering is deliberately **not** flipped for reverse. Our driver plans a reverse with the wheels
pointing the way `u` says (`driver.rear_free` mirrors the forward arc), and `car_control_test`
steers by the sign of angular.z whatever the direction, which matches.

Note: car_control repeats the last `/cmd_vel` it received. After a hand test with
`ros2 topic pub`, send `"{}"` to stop the car; Ctrl+C alone does not.
