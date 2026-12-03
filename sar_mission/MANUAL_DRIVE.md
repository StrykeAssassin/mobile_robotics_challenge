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

Coordinates are in metres. The origin is the yellow (SW) corner, x runs along the long wall towards blue, and y towards red. Obstacles are where the 2 Dec scan puts them.

## Marks to tape (tape measure from the yellow corner)

| Mark | x | y | Where |
|---|---|---|---|
| L | 1.20 | 2.20 | start of the long lane, between the cone nearest yellow and the small box |
| C4 | 5.72 | 2.60 | card lane, 4 m from the east wall |
| C1 | 8.72 | 2.60 | card lane, 1 m from the east wall |
| S | 4.60 | 0.95 | lap, south side, between the box on the south wall and the middle cone (tight: about 0.35 m each side) |
| E | 8.85 | 3.19 | lap, east side |
| N | 4.86 | 5.80 | lap, north side |
| W | 1.00 | 3.19 | lap, west side |

Also tape one card to the east (blue/green) wall at y = 2.60, at the usual card height, facing into the court.

The lap is a rounded rectangle through S, E, N and W, about 1.65 m radius at the corners. It runs outside all the obstacles. The planned route itself cuts across some of them (see the note at the end), so don't follow that.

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
| 3 | Cone passes | Drive past the middle cone (5.27, 1.47) heading east, from x 4.5 to 6.5: at y 0.97 (south of it), y 1.97 and y 2.47 (north). On the last pass, stop level with it. |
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
    --marks "0.75,0.75;1.2,2.2;5.72,2.6;8.72,2.6;4.6,0.95;8.85,3.19;4.86,5.8;1.0,3.19" \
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

## Note: the planned route cuts across obstacles

The known-map route only checks its waypoints against the map, not the straight lines between them. On the 2 Dec layout, five of the first lap's legs pass through or within 0.1 m of an obstacle:

- the cone nearest yellow;
- the middle cone;
- the box at (7.5, 1.9);
- the north cone;
- the low box at (3.0, 4.9).

The car then relies on the driver to dodge them, which matches the bumping and getting stuck near cones. This is next on the code list.
