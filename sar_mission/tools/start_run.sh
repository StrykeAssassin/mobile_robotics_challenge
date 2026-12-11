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
# 10 Dec: run modes. Asks whether cards and people are on the course (skip with CARDS=yes|no PEOPLE=yes|no,
# or give cards:= / people:= yourself). No cards = a driving rehearsal: the whole route, then the exit you pick.
has() { for a in "${@:2}"; do case "$a" in "$1":=*) return 0 ;; esac; done; return 1; }
yn() {   # yn "question" VAR_DEFAULT -> true / false
  local v="$2"
  while true; do
    if [ -z "$v" ]; then read -r -p "$1 (y/n): " v; fi
    case "$(echo "$v" | tr '[:upper:]' '[:lower:]')" in
      y|yes|true|1) echo true; return ;;
      n|no|false|0) echo false; return ;;
      *) v="" ;;
    esac
  done
}
EXTRA=()
if ! has manual "$@"; then
  if ! has cards "$@"; then
    CARDS_ON=$(yn "Cards on the course?" "${CARDS:-}")
    EXTRA+=("cards:=$CARDS_ON")
  else
    CARDS_ON=true; for a in "$@"; do case "$a" in cards:=false|cards:=no|cards:=0) CARDS_ON=false ;; esac; done
  fi
  if ! has people "$@"; then
    EXTRA+=("people:=$(yn "People on the court?" "${PEOPLE:-}")")
  fi
  # 11 Dec: EXIT=red (or exit_colour:=red) with cards on: always leave by that zone
  if [ "$CARDS_ON" = "true" ] && [ -n "${EXIT:-}" ] && ! has exit_colour "$@"; then
    EXTRA+=("exit_colour:=$(echo "$EXIT" | tr '[:upper:]' '[:lower:]' | tr -d ' ')")
  fi
  if [ "$CARDS_ON" = "false" ] && ! has exit_colour "$@"; then
    E="${EXIT:-}"
    while true; do
      if [ -z "$E" ]; then read -r -p "No cards, so no star to follow. Exit by (start / yellow / blue / green / red) [start]: " E; E=${E:-start}; fi
      E=$(echo "$E" | tr '[:upper:]' '[:lower:]' | tr -d ' ')
      case "$E" in start|yellow|blue|green|red) break ;; *) echo "  '$E' is not one of them"; E="" ;; esac
    done
    EXTRA+=("exit_colour:=$E")
  fi
fi
set -- "$@" "${EXTRA[@]}"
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
echo "Launch arguments: $*"
# Ctrl+C stops the launch, not this script: the report below still runs (a trap handler, not an ignore:
# an ignored SIGINT would be inherited by ros2 launch, and Ctrl+C would no longer stop it)
trap 'echo' INT
ros2 launch sar_mission car.launch.py prior_map:=course launch_zed:=true start_corner:="$C" "$@" 2>&1 | tee -i "$LOG"
trap - INT
# 10 Dec: keep this run's answer file, tracks and map (~/sar_run is cleared when the next run starts)
RUN_DIR=$(grep -o "run folder: [^ ]*" "$LOG" | tail -1 | cut -d' ' -f3)
if [ -n "$RUN_DIR" ] && [ -d ~/sar_run ]; then
  cp -r ~/sar_run "$RUN_DIR/sar_run" && echo "Answer file and map saved to $RUN_DIR/sar_run"
  [ -s ~/sar_run/answer.csv ] && { echo "--- answer.csv ---"; cat ~/sar_run/answer.csv; echo "------------------"; }
fi
# 8 Dec: load vs quality of this run, and a row in ~/run_logs/runs_summary.csv (tools/run_report.py)
python3 "$(dirname "$0")/run_report.py" 2>&1 | tee -a "$LOG"
