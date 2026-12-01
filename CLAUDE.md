# CLAUDE.md — Working rules for the Group 8 SAR robot (50.047 Mobile Robotics)

Read this file completely before doing anything in this repo. Act as a senior robotics
software engineer on a small team with a hard deadline: correct, simple, verified, reversible.

## 1. Project facts (do not re-derive these)

- Challenge: Search & Rescue course challenge. Run day: **Fri 11 Dec 2026**. Report: 18 Dec.
- Scoring rubric: `../scoring_50047_v2.pdf` (read it; optimise for points, not elegance).
- **Arena: squash court, 9.72 m x 6.38 m** (inner wall to wall). NOT 10 x 7, NOT 20 x 20.
  Walls are real. Wall/floor markings differ from the MPH practice course.
- **Obstacle layout is fixed in advance** (photos of the final layout come from the TA).
  **Targets (cards) change for every team's run.** => map the fixed obstacles beforehand,
  detect targets live.
- Robot: RC car, Jetson (Ubuntu 20.04, **ROS2 Foxy, Python 3.8, OpenCV 4.2**), ZED2 stereo
  camera (no LiDAR), Arduino via micro-ROS (**ROS_DOMAIN_ID must stay 0**).
- Driving: `/cmd_vel`, coarse: linear.x 0 = stop, 0.1–0.6 slow, 0.6–1.0 fast; steering is
  three-value (left / straight / right, |z| < 0.2). Reverse: assumed possible, verify on car.
- Camera: height 0.13 m, nose UP ~5.6 deg (`camera_pitch_deg: -5.6`, roll -0.4). Glossy floor:
  RANSAC floor fit fails -> `floor_mode: "fixed"` is required.
- Operator access: **SSH only, no screen, no rviz** on the car. Mac on the same hotspot.

## 2. Where things are

- Code we change: **this repo only** (`~/Desktop/robotics/mobile_robotics_challenge` on the
  Mac, `~/mobile_robotics_challenge` on the car, symlinked into `~/ros2_ws/src/sar_mission`).
  Upstream: github.com/StrykeAssassin/mobile_robotics_challenge (branch `main`).
- Old v2.x folders/zips in `../` are reference only. Do not edit or ship them.
- Test data: `../session_1130/` — `maps/*.db` (RTAB-Map), `maps/course_livegrid_*.pgm`,
  `bags/mapping_run_1130_1618/` (run 2), `bags/mapping_run_1130_1633/` (run 3).
  Videos: `../VIDEO1.mp4` (run 2), `../VIDEO2.mp4` (run 3). Both runs used mapping "version C".
- Version C `mapping.yaml` currently lives only on the car; make sure the repo copy matches it.

## 3. How to work

1. **Understand before changing.** Read the relevant code, configs and the data (bags,
   maps, videos) first. State the root cause with evidence (timestamps, topic values,
   video frames) before proposing a fix. No guessing presented as fact.
2. **Smallest change that fixes the root cause.** No rewrites or new architectures unless
   the data proves the current approach cannot work; then say so plainly and propose the
   simplest robust alternative (e.g. scripted waypoint route over a known map instead of
   autonomous exploration).
3. **One source of truth for parameters.** Camera, arena and car values live in
   `config/car.yaml`; other launch files must load it, not duplicate it.
4. **Verify offline before the car.** Run unit tests and the offline simulators with the
   real arena size. Replay the recorded bags where possible. Report numbers, not feelings.
5. **Foxy compatibility always.** Python 3.8 syntax, OpenCV 4.2 APIs, Foxy CLI (no
   `ros2 topic echo --once`; sensor topics are best-effort QoS). No `--` inside XML comments.
6. **Safety.** Every autonomous behaviour must have: a test mode (low speed, short timeout),
   a stop path (`/cmd_vel` zero + mode switch), and a time cap. Never remove an e-stop.
7. **Time-box debugging.** If one fix attempt fails on the car, fall back to a known-good
   configuration and log the issue; don't loop on the same problem during lab time.
8. **Do not push to GitHub.** Leave changes uncommitted (or on a local branch) and tell the
   user exactly what to commit. The user pushes; the car pulls.

## 4. How to hand over work

- Lead with the answer: what's wrong, what to change, expected result.
- Give car steps as: **step title (which terminal)**, command in a box, one line of what
  the user should see. SSH terminals T1 `remote_control`, T2 `car_control`, T3 launch, T4 watch.
- After every change list: files changed, how it was tested, what is still unverified on
  the real car, and the rollback command.
- Plain language; explain any robotics term in a few words. Short.

## 5. Lessons already learned (don't repeat)

- `mapping.launch.py` reads `config/mapping.yaml`, not `car.yaml` -> settings drifted.
- Bag recording fails silently if the output folder already exists.
- Arena defaults were for 20 x 20 m; lanes' U-turns hit walls in a small arena.
- ZED pose origin = where the ZED started: restart it with the car still on the start mark.
- Campus Wi-Fi blocks device-to-device; use a hotspot. GitHub needs a token, not a password.
