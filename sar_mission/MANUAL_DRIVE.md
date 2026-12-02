# Manual drive: measure the car and its sensors (about 15 minutes)

You drive with the remote; the car's sensors, localizer and card reader run and everything is recorded.
Nothing plans or drives. Afterwards `tools/manual_drive_report.py` turns the bag into the car's real
speed, turn radius, stopping distance, reverse response, camera pitch, phantom-obstacle rate, localizer
error and card read range. These go into the simulator (`offline_sim.py --car-model`) and `car.yaml`.

Arena coordinates in metres, origin at the yellow (SW) corner, x along the long wall towards blue,
y towards red. Obstacles are where the 2 Dec scan puts them (`config/course_squash.yaml`).

## Before you start

1. Tape three small marks on the floor with a tape measure. Measure each one from the yellow corner.
   - **L** = (1.20, 2.20). This is the start of the long lane, between the cone nearest yellow and the small box.
   - **C4** = (5.72, 2.60) and **C1** = (8.72, 2.60). These are 4 m and 1 m from the east (blue/green) wall.
2. Tape one card to the east wall at **(9.70, 2.60)**, at the usual card height, facing into the court.
3. Do the usual bring-up (remote_control, reset the Arduino, car_control, ZED). Then start:

       ros2 launch sar_mission car.launch.py start_corner:=yellow prior_map:=course manual:=true

   Wait for `START CHECK (map) OK`. The bag goes to `~/bags/manual_<MMDD_HHMMSS>`.
4. In a second terminal, run `python3 tools/health_check.py` and **steer a little with the remote while it
   runs**. Check that `/micro_ros_arduino_subscriber` shows changing `steer … throttle …` values. If that
   line says NONE, the remote isn't using that topic. Send me the output of `ros2 topic list` before
   driving, because without that topic the steering can't be measured.

**Do not press O.** Keep people off the court, and keep everyone standing still at the edge.

## The route

Drive slowly and smoothly. Hold the steering steady during each step: the report needs stretches of at
least 1.5 s with the same steering. After each stop, stand still for 3 s.

| # | What | How | Measures |
|---|---|---|---|
| 1 | Rest | Car on the yellow start mark facing blue. Stand still for 5 s. | pitch at rest, localizer at the mark |
| 2 | Straights | Drive to **L** and face east. Go straight east about 4 m at the **slow** speed, then stop. **Reverse** straight back to **L**, then stop. Do this twice slow and twice at the **normal** speed. | speed per throttle, start delay, roll after a stop, reverse, pitch when braking and reversing |
| 3 | Cone passes | Use the cone at (5.27, 1.47), in the middle of the yellow–blue half. Drive straight past it heading east from x ≈ 4.5 to 6.5: once 0.5 m south of it (y ≈ 0.97), once 0.5 m north (y ≈ 1.97) and once 1 m north (y ≈ 2.47). On the last pass, stop level with the cone. | phantom obstacles beside a real one, braking next to it |
| 4 | Card | Drive to **C4** facing the card. Creep towards the wall and stop for 3 s at **C4** (4 m), then at about 3 m, 2 m and 1.5 m, and at **C1** (1 m). Reverse out. | card read range |
| 5 | Lap | Do one slow lap of the court about 1.3 m from the walls, going round the obstacles the way you'd want the car to. On the way, stop for 3 s on each of the four corner start marks. | turning, localizer error at four marks, phantoms on the whole court |
| 6 | Circles (optional, outside the court) | On any open floor at least 4 × 4 m: two full-lock circles left and two right, slow. Keep recording. | the turn radius, each side separately |

If the car goes somewhere you didn't expect, stop and note the time. The bag has everything else.

## Afterwards

Stop the launch with Ctrl+C, so the bag closes cleanly. Copy the data the usual way (the ssh tar
command, from a terminal on the Mac). Then, on the laptop:

    python3 tools/manual_drive_report.py <bag folder> --start yellow \
        --marks "0.75,0.75;8.97,0.75;8.97,5.63;0.75,5.63;1.2,2.2;5.72,2.6;8.72,2.6" \
        --cards "9.70,2.60" --json car_model.json

Then try the simulator with the measured car:

    python3 tools/offline_sim.py --course-file config/course_squash.yaml --corner yellow --known-map \
        --cards-on-obstacles --lag --reverse --car-model car_model.json

What the report prints, and what each part changes:

- **Speed, response and reverse**: the simulator's car model, and the driver's stopping margins.
- **Turning**: `turn_radius`, `turn_radius_left` and `turn_radius_right` in `config/car.yaml`. The planner currently assumes 1.65 m for both sides.
- **Pitch**: shows whether the IMU-tilted floor plane (`floor_from_imu`) has enough room for the real swings.
- **Depth scan**: the share of hits that match nothing on the course map. On 2 Dec, 44% of obstacle events were phantoms. If phantom hits cluster in one spot, something real is missing from the course file. If they're scattered, it's the floor or noise.
- **Stops**: how far the localizer is from each taped mark.
- **Cards**: the read rate at each distance, which tells us how close the route has to pass cards.

The report also works on ordinary mission bags. Every bag now records `micro_ros_arduino_subscriber`,
so you get the same numbers from autonomous runs.
