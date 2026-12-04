# Manual mapping and measurement drive

Two runs, both driven by hand with the remote. Nothing plans or drives. **Press O once after launching** to switch car control to the joystick, and press O again afterwards to go back to autonomous.

- **Run 1 (about 10 min), the one that matters.** The sensors, localizer and card reader run and everything is recorded. `tools/manual_drive_report.py` turns the bag into numbers:
  - the car's speed, turn radius, stopping distance and reverse;
  - the camera pitch swings;
  - phantom obstacles, measured against the course map;
  - localizer error at taped marks;
  - card read range.

  These numbers go into `config/car.yaml` and the simulator (`offline_sim.py --car-model`). The run also saves a ZED map in `~/sar_run`.
- **Run 2 (optional, about 20 min).** An RTAB-Map (SLAM) map made by hand: `mapping.launch.py drive:=false`. Use it as a second reference beside the scan, and as the answer if the TA says the map must come from a SLAM package.

Coordinates are in metres. The origin is the yellow (SW) corner, x runs along the long wall towards blue, and y towards red. Obstacles are where the 3 Dec scan puts them. Pieces move 0.1-0.4 m between placements, so treat them as "about here".

## The route: one blue line

![Manual drive route](docs/manual_route.png)

Follow the blue line from START, slowly, and stop for 3 s at every numbered circle.

**Before you start, tape 4 marks** (the black squares), measuring from the yellow corner. The first number runs along the long wall towards blue, the second towards red:

| Mark | Along | Across |
|---|---|---|
| 2 | 4.60 m | 0.90 m |
| 3 | 9.00 m | 3.19 m |
| 4 | 3.30 m | 5.85 m |
| 5 | 1.30 m | 3.19 m |

Also tape a card to the blue/green end wall, 2.50 m from the yellow side wall, facing into the court.

## Run 1: measurement drive

On the car, in separate terminals (`source ~/ros2_ws/install/setup.bash` in each):

```bash
remote_control                                     # T1, then reset the Arduino
ros2 launch car_control car_control.launch.py      # T2
ros2 launch sar_mission car.launch.py start_corner:=yellow prior_map:=course manual:=true launch_zed:=true   # T3
python3 ~/mobile_robotics_challenge/sar_mission/tools/health_check.py                                        # T4
```

- **T3.** If you start the ZED in its own terminal as before, leave out `launch_zed:=true`, and start the ZED with the car already on the yellow start mark. Wait for `START CHECK (map) OK`.
- **T4.** Steer a little while it runs. `/micro_ros_arduino_subscriber` must show changing `steer … throttle …` values. If it says NONE, send `ros2 topic list` before driving.

**Press O once** (T2 shows `Button 0 Pressed once!`): the remote now drives. Then:

1. **START.** Put the car on the yellow start mark facing blue, and wait 5 s.
2. Drive slowly onto the blue line and along the bottom side, between the box on the wall and the cones. Stop on **mark 2**.
3. Go round the blue corner and up the end, then stop on **mark 3**.
4. Go round the green corner and **speed up to normal speed** along the top side, then brake to a stop on **mark 4**.
5. Go round the red corner and down the side, then stop on **mark 5**.
6. Go round the yellow corner and past the start area. Then follow the line as it curves up between the cones towards the card.
7. **Stops 6–10:** stop for 3 s each time the card is about **4, 3, 2, 1.5 and 1 m** away.
8. **Reverse** straight back about 2 m, then stop. Drive forward about 1.5 m, then stop. Reverse 2 m again, then stop.

Keep the steering steady, without small corrections. It's fine to be off the line by 20–30 cm.

Keep people off the court. When you're done, press Ctrl+C in T3 so the bag closes cleanly. The bag goes to `~/bags/manual_<MMDD_HHMMSS>`.

Copy the data from a terminal **on the Mac**:

```bash
ssh nvidia@<car-ip> "cd ~ && tar czf - bags/manual_* sar_run" > ~/Documents/GitHub/Robotics/manual_1203.tgz
cd ~/Documents/GitHub/Robotics && mkdir -p manual_1203 && tar xzf manual_1203.tgz -C manual_1203
cd mobile_robotics_challenge/sar_mission
python3 tools/manual_drive_report.py ../../manual_1203/bags/manual_<MMDD_HHMMSS> --start yellow \
    --marks "0.75,0.75;4.6,0.9;9.0,3.19;3.3,5.85;1.3,3.19" \
    --cards "9.70,2.50" --json car_model.json
python3 tools/offline_sim.py --course-file config/course_squash.yaml --corner yellow --known-map \
    --cards-on-obstacles --lag --reverse --car-model car_model.json
```

What the report prints, and what each part changes:

- **Speed, response and reverse:** the simulator's car model, and the driver's stopping margins.
- **Turning:** `turn_radius`, `turn_radius_left` and `turn_radius_right` in `config/car.yaml`. Measured 4 Dec: left 1.08 m, right 0.91 m (3 Dec, before the steering was fixed: right 1.4 m, left ~4 m). The planner uses 1.3 m for both sides, and the auto-mapper's loop goes clockwise (right turns, the tighter side).
- **Pitch:** shows whether the floor-tilt fix (`floor_from_imu`) has enough room for the real swings.
- **Depth scan:** the share of hits that match nothing on the course map (2 Dec: 44% of obstacle events were phantoms). If phantom hits cluster in one spot, something real is missing from the course file. If they're scattered, it's the floor or noise.
- **Stops:** how far the localizer is from each taped mark.
- **Cards:** the read rate at each distance, which tells us how close the route has to pass cards.

## Run 2 (optional): RTAB-Map map by hand

1. Stop Run 1's launch (and the ZED, if you started it separately). Put the car back on the yellow start mark facing blue.
2. Launch (T3). It starts the ZED, RTAB-Map, the depth scan and a bag; nothing drives:

   ```bash
   ros2 launch sar_mission mapping.launch.py start_corner:=SW start_heading:=edge drive:=false   # edge: facing blue
   ```

3. Wait 15 s. Then drive **the same blue line**, slowly and without the stops: **twice round the loop**, then the curve up towards the card end. Pause for about 1 s every metre or so.
4. Save the maps **before** stopping the launch (T4):

   ```bash
   ros2 run sar_mission save_map --ros-args -p topic:=/map -p out:=~/maps/course_manual -p start_corner:=SW
   ros2 run sar_mission save_map --ros-args -p topic:=/sar/grid -p out:=~/maps/course_manual_livegrid
   ```

5. Press Ctrl+C in T3. Then copy the RTAB-Map database straight away, because the next RTAB-Map start deletes it:

   ```bash
   cp ~/.ros/rtabmap.db ~/maps/course_manual_$(date +%m%d_%H%M).db
   ```

6. Copy to the Mac: `ssh nvidia@<car-ip> "cd ~ && tar czf - maps bags/mapping_run_*" > ~/Documents/GitHub/Robotics/mapping_1203.tgz`

The report works on this bag too: same command, with the `mapping_run_…` folder. Card reads will be empty, because the detector doesn't run here.

## Note: the car's route on the known map (changed 3 Dec)

Before 3 Dec, the known-map route only checked its waypoints against the map, not the straight legs between them, and five legs of the first lap ran through or within 0.1 m of a cone or box. Now every leg is checked too, and moved clear where it isn't.

The car still drives the ring and figure of eight. In the simulator, laps of `search_loop` found fewer cards, because the middle is never seen. Set `use_search_loop: true` in `car.yaml` to try the loop on the car.
