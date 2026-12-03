#!/usr/bin/env python3
"""Score the card recognizer on ZED videos (laptop; needs OpenCV with video support).

    python3 tools/eval_card_videos.py ~/captures/*.mp4
    python3 tools/eval_card_videos.py hostage_cartoon_01Dec2026.mp4 --every 15 --save-misses misses/

The class (and star colour) comes from the file name: hostage / injured / threat / survivorSafe or
safe, plus greenStar / redStar / blueStar / yellowStar / noStar. Side-by-side ZED recordings
(2560 x 720) are cut to the left camera. One frame per second by default (--every 30).

Prints, per video: frames where the right card was found, frames with a WRONG class (should be 0),
star readings right / wrong, card height range in pixels and time per frame. A miss is often a frame
where the card is out of view, covered or being moved: --save-misses writes them so you can look.
1-2 Dec 2026, all 12 videos (2364 frames): 83% found, 0 frames with a wrong class; on frames where
the card is visible (found just before and after) 94-98% at every size from 50 px (~4.5 m) up.
"""
import argparse
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from sar_mission.core.card_recognizer import CardRecognizer  # noqa: E402


def truth(name):
    n = name.lower()
    for key, cls in (('hostage', 'HOSTAGE'), ('injured', 'INJURED'), ('threat', 'THREAT')):
        if key in n:
            return cls, None
    if 'safe' not in n:
        return None, None
    for c in ('green', 'red', 'blue', 'yellow'):
        if c + 'star' in n:
            return 'SAFE', c
    return 'SAFE', 'none'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('videos', nargs='+')
    ap.add_argument('--every', type=int, default=30, help='use every Nth frame')
    ap.add_argument('--cards', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'cards'))
    ap.add_argument('--save-misses', default='')
    ap.add_argument('--width', type=int, default=0,
                    help='resize each frame to this width first (640 = what the car sees at ZED scale 2)')
    a = ap.parse_args()
    rec = CardRecognizer(a.cards)
    tot = [0, 0, 0]
    for path in a.videos:
        name = os.path.basename(path)
        cls, star = truth(name)
        if cls is None:
            print('%s: no class in the file name, skipped' % name)
            continue
        cap = cv2.VideoCapture(path)
        n = found = wrong = star_ok = star_bad = 0
        heights, times = [], []
        k = -1
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            k += 1
            if k % a.every:
                continue
            if frame.shape[1] > 2.5 * frame.shape[0]:            # side-by-side stereo: left camera
                frame = frame[:, :frame.shape[1] // 2]
            if a.width and frame.shape[1] != a.width:
                frame = cv2.resize(frame, (a.width, int(round(frame.shape[0] * a.width / float(frame.shape[1])))),
                                   interpolation=cv2.INTER_AREA)
            t = time.time()
            res = [r for r in rec.find_all(frame) if not r.back]
            times.append(time.time() - t)
            n += 1
            good = [r for r in res if r.cls == cls]
            found += bool(good)
            wrong += any(r.cls != cls for r in res)
            for r in good:
                heights.append(r.height_px())
                if star is not None:
                    star_ok += r.star == star
                    star_bad += r.star != star
            if a.save_misses and not good:
                os.makedirs(a.save_misses, exist_ok=True)
                cv2.imwrite(os.path.join(a.save_misses, '%s_%05d.jpg' % (name[:-4], k)), frame)
        tot[0] += found
        tot[1] += n
        tot[2] += wrong
        print('%-38s found %4d/%4d  wrong class %3d  star ok/bad %-9s card %s px  %.0f ms' % (
            name[:38], found, n, wrong, '%d/%d' % (star_ok, star_bad) if star else '-',
            '%d-%d' % (min(heights), max(heights)) if heights else '-',
            1000 * float(np.median(times)) if times else 0))
    if tot[1]:
        print('TOTAL found %d/%d (%.0f%%), frames with a wrong class %d' % (tot[0], tot[1], 100.0 * tot[0] / tot[1], tot[2]))


if __name__ == '__main__':
    main()
