"""run_report.py's 10 Dec additions: localizer holds and the exit from the log, the answer file review."""
import csv
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'tools'))
import run_report as R  # noqa: E402

LOG = """[localizer]: ZED tracking jumped (height changed 0.13 m in 1.0 s): dead-reckoning on the gyro
[localizer]: ZED tracking jumped (moved 0.46 m with the motors on stop): dead-reckoning on the gyro
[mission_manager]: [ 450.0s] chose exit gate: blue (NO COLOUR KNOWN, back to the start zone)
[mission_manager]: [ 471.5s] EXITED through the blue gate
"""


def test_holds_and_exit_from_the_log():
    out = R.from_log(LOG)
    assert out['tracking_jump_msgs'] == 2 and out['held_motors_stopped'] == 1
    assert out['exit_gate'].startswith('blue at 450.0s')
    assert out['exit_result'] == 'whole car in the blue zone at 471.5s'
    assert 'NOT finished' in R.from_log(LOG.splitlines()[2])['exit_result']


def write_run(tmp, written_at, entries, tracks):
    run = tmp / 'mission_1210_154535'
    (run / 'sar_run').mkdir(parents=True)
    json.dump({'written_at': written_at, 'answer_frame': 'red_corner', 'targets': entries},
              open(str(run / 'sar_run' / 'map_targets.json'), 'w'))
    with open(str(run / 'sar_run' / 'tracks.csv'), 'w') as f:
        w = csv.writer(f)
        w.writerow(['id', 'class', 'arena_x_m', 'arena_y_m'])
        for t in tracks:
            w.writerow(t)
    return str(run)


def test_answer_review(tmp_path):
    # squash court, red corner NW: judges x = 6.38 - arena y, judges y = arena x
    run = write_run(tmp_path, '2026-12-10 15:53:52',
                    [{'id': 44, 'class': 'INJURED', 'x': 4.58, 'y': 7.9},      # where the card was seen
                     {'id': 50, 'class': 'THREAT', 'x': 6.18, 'y': 4.52},      # snapped 0.30 m
                     {'id': 51, 'class': 'THREAT', 'x': 6.40, 'y': 2.0}],      # outside (x > 6.38)
                    [(44, 'INJURED', 7.9, 1.8), (50, 'THREAT', 4.22, 0.2), (51, 'THREAT', 2.0, -0.02)])
    out = R.answer_review(run)
    assert out['answer_lines'] == 3 and out['answer_classes'] == 'INJURED:1 THREAT:2'
    assert out['answer_outside_court'] == 1
    assert out['answer_moved'].startswith('1 of 3 lines moved') and '0.30 m' in out['answer_moved']


def test_an_answer_file_left_from_an_earlier_run_is_not_reviewed(tmp_path):
    run = write_run(tmp_path, '2026-12-10 15:30:00', [{'id': 1, 'class': 'SAFE', 'x': 1.0, 'y': 1.0}],
                    [(1, 'SAFE', 1.0, 5.38)])
    assert 'earlier run' in R.answer_review(run)['answer_lines']
