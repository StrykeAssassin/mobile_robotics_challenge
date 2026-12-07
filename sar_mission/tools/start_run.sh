#!/bin/bash
# Start the mission (terminal T3): asks for the start box colour, says where to put the car, then
# launches car.launch.py with start_corner set. Extra arguments go to the launch, e.g.
#   ~/mobile_robotics_challenge/sar_mission/tools/start_run.sh test_mode:=true detector:=false
# Or skip the question: START_COLOUR=yellow ~/mobile_robotics_challenge/sar_mission/tools/start_run.sh
C="${START_COLOUR:-}"
while true; do
  if [ -z "$C" ]; then
    read -r -p "Start box colour (yellow / blue / green / red): " C
  fi
  C=$(echo "$C" | tr '[:upper:]' '[:lower:]' | tr -d ' ')
  case "$C" in
    yellow) WHERE="inner corner of the yellow box, facing BLUE: front bumper just behind the line towards blue, side just inside the line towards red"; break ;;
    red)    WHERE="inner corner of the red box, facing GREEN: front bumper just behind the line towards green, side just inside the line towards yellow"; break ;;
    blue)   WHERE="CENTRE of the blue box, facing YELLOW, squared to the long wall"; break ;;
    green)  WHERE="CENTRE of the green box, facing RED, squared to the long wall"; break ;;
    *) echo "  '$C' is not a start colour"; C="" ;;
  esac
done
echo
echo "Car: $WHERE."
echo "Leave it still until the log says START CHECK, then press O."
echo
# everything the run prints also goes to ~/run_logs (7 Dec: two localizer crashes left no traceback)
mkdir -p ~/run_logs
LOG=~/run_logs/run_$(date +%m%d_%H%M%S)_$C.log
echo "Log: $LOG"
ros2 launch sar_mission car.launch.py prior_map:=course launch_zed:=true start_corner:="$C" "$@" 2>&1 | tee "$LOG"
