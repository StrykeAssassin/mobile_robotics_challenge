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

## 3. car_control: stop replaying old commands (6 Dec)

`car_control/car_control_test.cpp` here is the whole file as it should be on the car
(`car_control_test.cpp.4dec` is the copy taken off the car on 4 Dec, with the section 2 fix in it).
On 4 Dec, with the driver stopped, the car reversed on its own as soon as O was pressed: in
autonomous mode car_control re-sent its **last** `/cmd_vel` value forever, because its 0.15 s
"no message" timeout was reset by every joystick message, and with the remote on it never ran out.
Changes:
- `/cmd_vel` has its own timeout (0.5 s, the same as the Arduino's): after it, the car is sent stop
  (97100) **and** the stored command is cleared, so it can't come back.
- Pressing O clears the stored autonomous command, so autonomous mode starts from stop.
- Speeds between 0 and 0.1 now mean stop, and speeds above 1.0 mean the top band. Both used to keep
  the previous throttle.
- Joystick mode is unchanged.

Install on the car (T2 stopped):

    cp ~/ros2_ws/src/car_control/src/car_control_test.cpp ~/car_control_test.cpp.before_6dec
    cp ~/mobile_robotics_challenge/car_side/car_control/car_control_test.cpp ~/ros2_ws/src/car_control/src/
    cd ~/ros2_ws && colcon build --packages-select car_control

Check: start T1/T2 and the stack with no driver, press O: the car must stay still, and T2 prints
`No /cmd_vel for 0.50 s: stopping.` once.

## 4. Arduino firmware: brake on stop (7 Dec)

At neutral (100) the car rolled 0.4-0.5 m, sometimes up to 1 m, after a stop, which is more than the
driver's 0.45 m stop distance: on 7 Dec it nosed into boxes it had stopped for. The firmware now
brakes: a stop (throttle 100) within 1.5 s of a forward command holds the ESC's brake (`brakeThrottle`
80) for `brakeMs` 400 ms, then goes to neutral. The 0.5 s no-message stop brakes the same way.
After a brake the ESC treats the next below-neutral as reverse, so the double tap is skipped then
(`isReversing = 1`). `useBrake = false` gives the old behaviour.

Before using it in a run, test it, in this order:
1. **Wheels off the ground.** Forward with the remote or `ros2 topic pub`, then stop: the wheels must
   stop within about half a second. Then forward, stop, reverse: the wheels must turn backwards (if
   they don't, the ESC wants the double tap after a brake: delete `isReversing = 1;` in `startBrake`).
2. **On the court.** From full forward, stop next to a tape mark and measure the roll, with
   `useBrake` true and false. Aim for under 0.2 m. Still rolling: raise `brakeMs` or lower `brakeThrottle`.

Flash as in section 1. The old firmware is in git (`git show HEAD~1:car_side/firmware/...`).

## 5. Things found in car_control (7 Dec, not changed)

- O (`buttons[1]`) toggles car_control between autonomous (`/cmd_vel`) and the joystick. In joystick
  mode, with the sticks centred, the Arduino gets 97100 (stop). That fits 16:43:26 and 16:26:42 on
  7 Dec (exactly 97100 while the mission drove), but /joy wasn't recorded, so it can't be confirmed.
  The toggle carries over between runs while car_control keeps running. /joy is recorded from now on.
- The "emergency brake" (`axes[5] == -1`) sets throttle 150, which the Arduino caps at 105:
  **full forward**, not a brake. Don't use that trigger.
