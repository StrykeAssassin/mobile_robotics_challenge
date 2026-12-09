#!/bin/bash
# Start the mission (terminal T3): asks for the start box colour, says where to put the car, then
# launches car.launch.py with start_corner set. Extra arguments go to the launch, e.g.
#   ~/mobile_robotics_challenge/sar_mission/tools/start_run.sh zed_profile:=lite
# (do not add detector:=false for a real run: no card can be read without it; 7 Dec 13:14 had it off)
# Or skip the question: START_COLOUR=yellow ~/mobile_robotics_challenge/sar_mission/tools/start_run.sh
for a in "$@"; do
  case "$(echo "$a" | tr '[:upper:]' '[:lower:]')" in
    detector:=false|detector:=0|detector:=no)
      echo "!! detector:=false: the card detector will NOT run, so no card can be read this run."
      read -r -p "   Type 'yes' to start without it (anything else stops): " OK
      [ "$OK" = "yes" ] || { echo "Stopped. Start again without detector:=false."; exit 1; } ;;
  esac
done
# 9 Dec: the car ran older code than we thought (lite_ultra and region_threads:= silently did nothing)
python3 "$(dirname "$0")/preflight.py" "$@"
case $? in
  2) echo "Stopped: fix the above first."; exit 1 ;;
  1) read -r -p "   Type 'yes' to start anyway (anything else stops): " OK
     [ "$OK" = "yes" ] || { echo "Stopped."; exit 1; } ;;
esac
echo
C="${START_COLOUR:-}"
while true; do
  if [ -z "$C" ]; then
    read -r -p "Start box colour (yellow / blue / green / red): " C
  fi
  C=$(echo "$C" | tr '[:upper:]' '[:lower:]' | tr -d ' ')
  case "$C" in
    yellow) WHERE="CENTRE of the yellow box, facing BLUE"; break ;;
    red)    WHERE="CENTRE of the red box, facing GREEN"; break ;;
    blue)   WHERE="CENTRE of the blue box, facing YELLOW"; break ;;
    green)  WHERE="CENTRE of the green box, facing RED"; break ;;
    *) echo "  '$C' is not a start colour"; C="" ;;
  esac
done
echo
echo "Car: $WHERE."
echo "     Car centre in the middle of the taped box: rear bumper 0.34 m from the end wall,"
echo "     side 0.22 m from the side wall (centre 0.53 m / 0.38 m), square to the side wall."
echo "Leave it still until the log says START CHECK, then press O."
echo
# everything the run prints also goes to ~/run_logs (7 Dec: two localizer crashes left no traceback)
mkdir -p ~/run_logs
LOG=~/run_logs/run_$(date +%m%d_%H%M%S)_$C.log
echo "Log: $LOG"
# Ctrl+C stops the launch, not this script: the report below still runs (a trap handler, not an ignore:
# an ignored SIGINT would be inherited by ros2 launch, and Ctrl+C would no longer stop it)
trap 'echo' INT
ros2 launch sar_mission car.launch.py prior_map:=course launch_zed:=true start_corner:="$C" "$@" 2>&1 | tee -i "$LOG"
trap - INT
# 8 Dec: load vs quality of this run, and a row in ~/run_logs/runs_summary.csv (tools/run_report.py)
python3 "$(dirname "$0")/run_report.py" 2>&1 | tee -a "$LOG"
