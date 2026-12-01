# Group 8: test session, Tue 1 Dec 2026 (squash court)

What happened today, what went wrong, why, what we propose, and what to check next time.
Court: 9.72 x 6.38 m. Run day: 11 Dec.

**Repo state:** `main` is at **f72e23f** (pushed). None of the fixes below are in the repo. The proposed
code fix is in `proposed_fixes.patch` and `test_missing_depth.py`, both in this folder.

## In short

- The map is noisy mainly because the **ZED's position tracking jumps** when the camera gets about 0.3 m
  from a wall or box. Everything mapped after a jump is turned or shifted.
- The **fake obstacles**, and the car getting **stuck on an empty court**, come from a **bug in our
  missing-depth check** (`depth_scan`). It treats normal parts of the image as "no depth", so on an empty
  floor many directions read "blocked at 1.2 m".
- The **camera tilt setting is fine** and **floor reflections are not the problem**.
- Proposed: try a **setting change first** (`unknown_fraction`). The code fix in the patch is only needed if
  the setting isn't enough.

## 1. What we did today

- **Firmware:** the Arduino runs our micro-ROS sketch again (`car_side/firmware/carControlMicroROS`, same
  throttle logic as Sunny2).
- **Reverse works now.**
  - Before: `car_control` sent 95-97, but the Arduino only reversed at 93 or below, and it skipped the
    "select reverse" double tap after a forward command. Fixed in 3dfd676.
  - Then made gentler in f72e23f: every reverse runs at 95, and `reverse_time` is 0.6 s. 1.0 s and 1.5 s
    went too far, because the car rolls on after the stop.
- **Run 1** (15:25, bag `mapping_run_1201_152507`, 14 min): auto mapper on the court with the course obstacles.
- **Run 2** (15:42, bag `mapping_run_1201_154219`): auto mapper on the empty court.
- **Run 3:** empty court again, with `unknown_fraction: 1.01` (missing-depth check switched off) so the car
  could drive. The live grid was saved: `emptycourt_livegrid.pgm/.yaml`, `emptycourt_map.png`.
- **Simulator check of `reverse_time`** (offline, 6 layouts each):
  - 0.6 s: score 71.0, exits 2/6, bumps 8.0
  - 1.0 s: score 74.7, exits 4/6, bumps 15.0
  - 1.5 s: score 74.5, exits 1/6, bumps 0.3

  The sample is small, so there's no clear winner. Decide on the car (checklist step 6).

## 2. Problems we saw

- **Run 1:** noisy map, with walls drawn twice at an angle and fake obstacles.
- **Run 2:** the car got stuck on an **empty** court. The scan said "blocked at 1.2 m" in many directions
  with nothing there.
- **Run 3 (empty court, check off):** the car drove, but the **map was still noisy**: messy, doubled walls,
  **free space drawn outside the walls**, and the outline doesn't line up with the court.
- **Data:** the run 2 bag copy on the Mac is cut off (only the first ~40 s could be recovered). There's no
  run 3 bag on the Mac.

## 3. What caused them (most important first)

### 3.1 ZED tracking jumps near walls: doubled, rotated walls

Evidence from run 1:
- For the first 3 minutes the camera's heading matched the IMU gyro within 1.3 deg.
- At 215 s the heading jumped 12.5 deg while the gyro saw no turn. More jumps of 3-5 deg followed at
  234-254 s.
- The camera's height crept up to +1.7 m (240 s) and +2.7 m (300 s), on a flat floor.
- Each time, the car was nose-in about 0.3 m from a surface, and most of the image had no depth (up to 71 of
  110 beams).

Every jump turns or shifts everything mapped after it, so walls appear twice at an angle.

**This can also hit the scored run.** The car stops at 0.45 m and then rolls on 0.4-0.5 m, so it often ends
up about 0.3 m from whatever it faces.

### 3.2 Bug in the missing-depth check: fake obstacles at 1.2 m, car stuck

**What the check is for:** if a big part of the floor just in front has no depth (a black or shiny object
the ZED can't measure), the scan reports "obstacle at 1.2 m" in that direction.

**Evidence:** with the car standing still at the start of the empty court, 40 (run 1) and 50 (run 2) of the
110 beams were set to 1.2 m.

**Why:** the check counts the wrong pixels as missing:
- depth further than 6 m (a real reading, not a hole);
- image rows above the horizon (the code assumes a level camera; ours points 5.6 deg up);
- the floor right in front of the bumper, closer than the ZED minimum of 0.3 m, which never has depth.

On a perfectly empty floor about 30% of the checked pixels count as missing. A little glare pushes a
direction over the 40% limit (`unknown_fraction: 0.4`).

**Effects:** the mapper draws those beams as obstacles 1.2 m away (fake obstacles), and the driver sees
"blocked" (run 2 stuck).

### 3.3 Free space through the walls (run 3, check off)

Where the ZED gets no depth at all (a blank white wall), the scan says "nothing there", and the mapper
clears 3 m in that direction, straight through the wall.

### 3.4 Start pose not what the code expects: map doesn't line up with the court

At the start of both runs the scan shows a straight wall on the car's **left**, about 0.4 m away.

The code (`start_corner: SW`, `start_heading: edge`) assumes something different: the car faces along the
long wall, with that wall on its **right**, 0.75 m away. So the map comes out mirrored and shifted against the
court outline.

### Why the empty-court map (run 3) was still noisy

There's no bag of run 3, so this is inferred from runs 1 and 2. Three things combine:
- tracking jumps near walls (3.1): doubled walls;
- no-depth walls cleared through (3.3): free space outside the walls;
- the mirrored start (3.4): the outline doesn't match the court.

### Ruled out or minor

- **Camera tilt setting:** fine. The IMU on the day gave pitch -5.3 (run 1) and -6.3 (run 2), roll -0.7 and
  -0.6. `car.yaml` has -5.6 and -0.4, so it's less than 1 deg off.
- **Floor reflections:** the glossy floor gives few clean floor points, but reflections appear *below* the
  floor, so they don't create obstacles.
- **People in the court:** we can't tell without camera images. The "obstacles" at the start were the wall.
- **Scan rate:** 7.4 per second, with 6 gaps over 0.5 s in run 1. Minor.

## 4. Proposed fixes (NOT applied)

### 4.1 Settings and handling, no code (try these first)

- **`unknown_fraction`** (`depth_scan` section of `config/car.yaml`). Today's 0.4 gets the car stuck on an
  empty floor. Try 0.5, then 0.6, with the empty-court check (step 4), and keep the lowest value that shows
  0-2 beams at 1.2 m.
  - Trade-off (offline estimate): a box the ZED can't see is still flagged when it's closer than about 0.75 m
    with 0.5, and about 0.55 m with 0.6.
  - **Never use 1.01 for the scored run**: the car would be blind to such boxes.
- **`reverse_time`:** keep 0.6 s for now and choose it on the floor (step 6). Aim for 0.2-0.4 m backwards in
  total, including the roll after the stop.
- **Softer reverse pulse (firmware), proposed:** change `minThrottle` from 50 to 85 in
  `carControlMicroROS.ino`. The "select reverse" pulse is a 100 ms hard brake at 50; 85 is gentler. If the
  car no longer reverses with 85, go back to 50 (or try 70).
- **Start position:** place the car exactly as the code assumes, or tell the code the real corner.
  - SW corner: facing along the long wall, with that wall on the car's **right** and the court on its left.
  - Measure from the car's centre to both walls and set `start_inset` (0.75 = centre of the 1.5 m zone).
  - Start the ZED with the car on the start mark, so position starts at zero there.
- **Driving:** keep the camera at least 0.5 m from any wall or box it faces. When mapping by hand, turn away
  earlier.

### 4.2 Code fix, in `proposed_fixes.patch` (only if 4.1 isn't enough)

What the patch changes:
- **`core/floor.py` and `nodes/depth_scan.py`:** the check counts only pixels with no depth at all. It uses
  the floor plane from `car.yaml` (height, pitch, roll) to look only at the floor 0.4-1.5 m ahead.
- **`config/car.yaml`:** one new setting, `unknown_near_min: 0.4`. It must stay above the ZED `min_depth`
  of 0.3.
- **`tools/response_test.py`:** new option `--secs`, to test one reverse exactly as long as `reverse_time`.
- **`test_missing_depth.py`** (goes in `sar_mission/test/`): 6 offline tests using our camera's real numbers.

Effect (offline only, never run on the car):
- Empty court: nothing flagged (today's code counts about 1/3 of the pixels as missing).
- A no-depth box is flagged when it's closer than about 0.65 m.
- All 74 offline tests passed with the patch.

To apply it later (on the Mac):
```bash
cd ~/Desktop/robotics/mobile_robotics_challenge
git apply ../session_1201/proposed_fixes.patch
cp ../session_1201/test_missing_depth.py sar_mission/test/
```
The patch applies cleanly to f72e23f. Commit and push as usual after review.

### 4.3 If tracking jumps continue (not prepared yet)

- ZED wrapper setting `pos_tracking.two_d_mode: true`, which stops the height drift.
- Mapper skips scans when the camera heading jumps but the gyro doesn't turn.
- Mapper clears less far (1.5 m instead of 3 m) in directions with no depth.

## 5. Next lab session checklist (in this order)

Terminals: **T1** `remote_control`, **T2** `car_control`, **T3** launch, **T4** checks.
Do the usual bring-up first (remote_control, Arduino reset, car_control, ZED).

**Step 1. Pull and build (T3)**
```bash
cd ~/mobile_robotics_challenge && git pull && cd ~/ros2_ws && colcon build --packages-select sar_mission && source install/setup.bash
```
You should see `1 package finished`.

**Step 2. Check the settings that will load (T3)**
```bash
grep -n "unknown_fraction\|reverse_time\|camera_pitch" ~/ros2_ws/install/sar_mission/share/sar_mission/config/car.yaml
```
You should see `camera_pitch_deg: -5.6`, `reverse_time: 0.6`, `unknown_fraction: 0.4`.

**Step 3. Check the ZED depth limit (T3)**
```bash
grep -rn --include=*.yaml "min_depth\|two_d_mode" ~ 2>/dev/null | grep zed
```
You should see `min_depth: 0.3`. Write down the `two_d_mode` value (don't change it yet).

**Step 4. Empty-court check, to choose `unknown_fraction` (T3 and T4)**

Setup: ZED running, car in the middle of the court facing along the long side, nobody within 3 m in front.
**Don't press O** (the car must not drive).

In T3:
```bash
ros2 launch sar_mission car.launch.py mission:=false detector:=false
```
In T4:
```bash
cd ~/mobile_robotics_challenge/sar_mission && python3 tools/scan_check.py --empty
```
Read `missing-depth beams at 1.2 m: N`. With today's 0.4, expect a large N (around 40-50; that's the bug).

Then try 0.5. Stop T3, change the setting, rebuild (step 1), launch again and re-run the check:
```bash
sed -i 's/unknown_fraction: 0.4 /unknown_fraction: 0.5 /' ~/mobile_robotics_challenge/sar_mission/config/car.yaml
```
Then 0.6 the same way (replace `0.5 ` with `0.6 `).

Keep the lowest value that gives N = 0-2, and tell Lwin, so it goes into the repo. If even 0.6 gives more
than 5, the code fix (4.2) is needed, and the depth bag (section 6) would help.

**Step 5. Softer reverse pulse (Arduino laptop, then T4)**

1. In `carControlMicroROS.ino`, change `const int minThrottle = 50;` to `85`.
2. Flash it the same way as on 1 Dec, reset the Arduino, restart T1 and T2, press O.
3. Wheels up: send a reverse and check the wheels turn backwards smoothly (just watch).
4. On the floor, 2 m clear behind, run this 3 times:
```bash
python3 tools/response_test.py reverse
```
You should see a first-motion time (not `NEVER`) and `moved -0.3 m` or more each time. If it shows `NEVER`,
put 50 back and flash again.

**Step 6. Choose `reverse_time` (during step 9, or with the patch)**

- In the test-mode run (step 9), watch each reverse. It should back the car 0.2-0.4 m: put tape on the floor
  to judge.
- Afterwards, `python3 tools/bag_report.py <bag folder>` (on the laptop) shows how many reverses really
  moved the car back.
- Less than 0.15 m back: try 0.8. More than 0.5 m: try 0.4.
- If the patch is applied, you can measure it directly instead:
  `python3 tools/response_test.py reverse --secs 0.6`.

**Step 7. Position test near a wall (T3 and T4)**

Restart the ZED with the car on the start mark. In T4:
```bash
ros2 topic echo /zed/zed_node/odom --qos-reliability best_effort | grep -A3 "position:"
```
(Ctrl+C to stop.)

1. Drive one lap by hand, at least 0.5 m from the walls, and come back to the mark. x and y should be within
   0.3 m of 0, and z within 0.1 m.
2. Then drive nose-in to a wall until about 0.3 m away, wait 5 s, back off, return to the mark and read again.

If it's now off by more than 0.3 m, or z jumped, the ZED loses tracking close to walls. Tell Lwin (fixes in 4.3).

**Step 8. Hand mapping run (T3)**

Setup: no people or cards in the court. Car on the SW mark as the code expects (long wall on its right).
Measure `start_inset` first.
```bash
ros2 launch sar_mission mapping.launch.py drive:=false start_corner:=SW
```
Drive slowly: two laps about 1 m from the walls, staying at least 0.5 m from anything you face. Stop with
**one** Ctrl+C, and wait until every process has exited before copying anything.

**Step 9. Mission in test mode (T3), with the value from step 4**
```bash
ros2 launch sar_mission car.launch.py test_mode:=true start_corner:=SW
```
You should see the car leave the start zone (not stuck at 1.2 m) and stop by itself 90 s after it first moves.

**Step 10. Copy to the Mac** (new folder, e.g. `session_1202`)

- Every bag folder. Check each first: `ros2 bag info <folder>` must not show an error.
- `~/sar_run` and the live grid files.
- `~/.ros/rtabmap.db`, copied only after RTAB-Map is stopped (it's overwritten on every launch).

## 6. Extra data that would settle the open questions

- **A 30 s depth bag:** car on the start mark, then facing a wall at 1.0, 0.5 and 0.3 m. It shows exactly
  where depth is missing (about 4 MB/s; stop with Ctrl+C):
```bash
ros2 bag record -o ~/bags/depth_check /zed/zed_node/depth/depth_registered /zed/zed_node/depth/camera_info /zed/zed_node/rgb/image_rect_color/compressed /zed/zed_node/odom /zed/zed_node/imu/data /sar/scan /sar/floor
```
- **The run 3 bag**, and complete copies of every bag (run 2's copy was cut off).
- **Photos** of each court wall and the floor (plain white walls? glass back wall?), and of how the judges
  place the car in the start zone.
- **The RTAB-Map database** from one mapping run.

## 7. Files in this folder

- `read.md`: this summary.
- `proposed_fixes.patch`: the proposed code fix (4.2), not applied.
- `test_missing_depth.py`: the tests that go with it.
- `mapping_run_1201_152507/`, `mapping_run_1201_154219/`: run 1 and run 2 bags (run 2 is cut off).
- `emptycourt_livegrid.pgm/.yaml`, `emptycourt_map.png`: run 3 map.
- `Group8_TestRun_1Dec_summary.txt`: an older draft written before the fixes were taken out of the repo. It
  says the fixes are in the repo, which is no longer true. Use this `read.md` instead.
