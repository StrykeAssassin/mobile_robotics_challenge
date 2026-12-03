# Manual mapping and measurement drive

Two runs, both driven by hand with the remote. Nothing plans or drives. **Never press O.**

- **Run 1 (about 15 min), the one that matters.** The sensors, localizer and card reader run and everything is recorded. `tools/manual_drive_report.py` turns the bag into numbers:
  - the car's speed, turn radius, stopping distance and reverse;
  - the camera pitch swings;
  - phantom obstacles, measured against the course map;
  - localizer error at taped marks;
  - card read range.

  These numbers go into `config/car.yaml` and the simulator (`offline_sim.py --car-model`). The run also saves a ZED map in `~/sar_run`.
- **Run 2 (optional, about 20 min).** An RTAB-Map (SLAM) map made by hand: `mapping.launch.py drive:=false`. Use it as a second reference beside the scan, and as the answer if the TA says the map must come from a SLAM package.

Coordinates are in metres. The origin is the yellow (SW) corner, x runs along the long wall towards blue, and y towards red. Obstacles are where the 3 Dec scan puts them. Pieces move 0.1-0.4 m between placements, so treat them as "about here".

## Marks to tape (tape measure from the yellow corner)

| Mark | x | y | Where |
|---|---|---|---|
| L | 1.20 | 2.20 | start of the long lane, between the cone nearest yellow and the small box |
| C4 | 5.72 | 2.60 | card lane, 4 m from the east wall |
| C1 | 8.72 | 2.60 | card lane, 1 m from the east wall |
| S | 4.60 | 0.90 | lap, south side, between the box on the south wall and the middle cone |
| E | 9.00 | 3.19 | lap, east side |
| N | 4.86 | 5.85 | lap, north side |
| W | 1.30 | 3.19 | lap, west side |

Also tape one card to the east (blue/green) wall at y = 2.60, at the usual card height, facing into the court.

The lap is a rounded rectangle through S, E, N and W, with corners of 1.75 m radius. It is stored in the course file as `search_loop`. It keeps about 0.3 m from every piece, the most any smooth loop gets on this court with the car's turning circle.

## Run 1: measurement drive

![Run 1](docs/manual_run1.png)

On the car, in separate terminals (`source ~/ros2_ws/install/setup.bash` in each):

```bash
remote_control                                     # T1, then reset the Arduino
ros2 launch car_control car_control.launch.py      # T2
ros2 launch sar_mission car.launch.py start_corner:=yellow prior_map:=course manual:=true launch_zed:=true   # T3
python3 ~/mobile_robotics_challenge/sar_mission/tools/health_check.py                                        # T4
```

- **T3.** If you start the ZED in its own terminal as before, leave out `launch_zed:=true`, and start the ZED with the car already on the yellow start mark. Wait for `START CHECK (map) OK`.
- **T4.** Steer a little while it runs. `/micro_ros_arduino_subscriber` must show changing `steer … throttle …` values, and the colour image must be `640 x 360`. If the Arduino line says NONE, the remote doesn't use that topic: send `ros2 topic list` before driving.

Hold the steering steady for at least 1.5 s at a time, and stand still for 3 s after every stop.

| # | What | How |
|---|---|---|
| 1 | Rest | Car on the yellow start mark facing blue, still for 5 s. |
| 2 | Straights and reverse | Drive to **L** and face east. Go straight about 4 m, stop, reverse back to **L**, stop. Do this twice at slow speed and twice at normal speed. |
| 3 | Cone passes | Drive past the middle cone, about (5.69, 1.37), heading east from x 4.9 to 6.9: 0.5 m south of it (y about 0.87, the lap line), 0.5 m north (y about 1.87) and 1 m north (y about 2.37). If the cone sits elsewhere today, keep the same distances from it. On the last pass, stop level with it. |
| 4 | Card | From **C4** facing the card, creep towards the wall. Stop for 3 s at C4 (4 m), then at about 3 m, 2 m and 1.5 m, and at **C1** (1 m). Reverse out. |
| 5 | Lap | One slow lap anticlockwise through S, E, N and W, stopping for 3 s on each. |
| 6 | Circles (optional) | Outside the court on open floor at least 4 × 4 m: two full-lock circles left and two right, slow. |

Keep people off the court. When you're done, press Ctrl+C in T3 so the bag closes cleanly. The bag goes to `~/bags/manual_<MMDD_HHMMSS>`.

Copy the data from a terminal **on the Mac**:

```bash
ssh nvidia@<car-ip> "cd ~ && tar czf - bags/manual_* sar_run" > ~/Documents/GitHub/Robotics/manual_1203.tgz
cd ~/Documents/GitHub/Robotics && mkdir -p manual_1203 && tar xzf manual_1203.tgz -C manual_1203
cd mobile_robotics_challenge/sar_mission
python3 tools/manual_drive_report.py ../../manual_1203/bags/manual_<MMDD_HHMMSS> --start yellow \
    --marks "0.75,0.75;1.2,2.2;5.72,2.6;8.72,2.6;4.6,0.9;9.0,3.19;4.86,5.85;1.3,3.19" \
    --cards "9.70,2.60" --json car_model.json
python3 tools/offline_sim.py --course-file config/course_squash.yaml --corner yellow --known-map \
    --cards-on-obstacles --lag --reverse --car-model car_model.json
```

What the report prints, and what each part changes:

- **Speed, response and reverse:** the simulator's car model, and the driver's stopping margins.
- **Turning:** `turn_radius`, `turn_radius_left` and `turn_radius_right` in `config/car.yaml`. The planner currently assumes 1.65 m for both sides.
- **Pitch:** shows whether the floor-tilt fix (`floor_from_imu`) has enough room for the real swings.
- **Depth scan:** the share of hits that match nothing on the course map (2 Dec: 44% of obstacle events were phantoms). If phantom hits cluster in one spot, something real is missing from the course file. If they're scattered, it's the floor or noise.
- **Stops:** how far the localizer is from each taped mark.
- **Cards:** the read rate at each distance, which tells us how close the route has to pass cards.

## Run 2 (optional): RTAB-Map map by hand

![Run 2](docs/manual_run2.png)

1. Stop Run 1's launch (and the ZED, if you started it separately). Put the car back on the yellow start mark facing blue.
2. Launch (T3). It starts the ZED, RTAB-Map, the depth scan and a bag; nothing drives:

   ```bash
   ros2 launch sar_mission mapping.launch.py start_corner:=SW drive:=false
   ```

3. Wait 15 s, then drive slowly. Pause for about 1 s every metre or so, and don't turn on the spot:
   - **A:** two laps anticlockwise through S, E, N and W.
   - **B:** one lap clockwise.
   - **C:** the two middle lanes, east along y = 2.2 (from x 1.2 to 6.5), then west along y = 4.2 (from x 7.0 to 1.3).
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
