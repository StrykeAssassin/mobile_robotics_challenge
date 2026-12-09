"""Card recognition on the car's time budget (8 Dec): horizon filter, back checks, fallback switches."""
import glob
import math
import os

import numpy as np
import pytest

from sar_mission.core.perception import horizon_fn, standing_card

CARDS = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'cards')
K360 = (265.0, 265.0, 320.0, 180.0)          # ~ the ZED's left camera at 640 x 360


def _plane(pitch_up_deg, cam_h=0.133):
    a = math.radians(pitch_up_deg)
    return (np.array([0.0, -math.cos(a), math.sin(a)]), cam_h)     # n points up, in the optical frame


def test_horizon_row_level_and_nose_up():
    assert horizon_fn(_plane(0.0), K360)(320.0) == pytest.approx(180.0)
    # nose up 9.5 deg (the car with the monitor on): horizon fy * tan(9.5) below the centre
    assert horizon_fn(_plane(9.5), K360)(320.0) == pytest.approx(180.0 + 265.0 * math.tan(math.radians(9.5)))
    assert horizon_fn((np.array([0.0, 0.1, 0.99]), 0.1), K360) is None        # not a floor seen from above


def test_horizon_is_where_a_standing_card_crosses():
    """A card standing on the floor 2 m ahead: its top is above the horizon, its bottom below."""
    row = horizon_fn(_plane(9.5), K360)
    a = math.radians(9.5)

    def project(y_up, z_fwd):          # world point (height above the lens, forward) -> image row
        yc = -y_up * math.cos(a) + z_fwd * math.sin(a)         # camera y (down), pitched up by a
        zc = y_up * math.sin(a) + z_fwd * math.cos(a)
        return 180.0 + 265.0 * yc / zc
    top, bottom = project(0.42 - 0.133, 2.0), project(-0.133, 2.0)
    assert top < row(320.0) < bottom


def test_standing_card_depth_check():
    fy = 265.0
    depth = np.full((360, 640), np.nan, np.float32)
    # an upright card 2 m away: fy * 0.42 / 2 = 56 px tall, same depth top to bottom
    depth[150:206, 100:140] = 2.0
    assert standing_card(depth, [100, 150, 140, 206], fy, fy) is True
    # a pale floor patch seen from 13 cm up: the top of the box is much further away than the bottom
    depth[250:300, 300:340] = np.linspace(3.5, 1.2, 50)[:, None]
    assert standing_card(depth, [300, 250, 340, 300], fy, fy) is False
    # card-like and upright, but far too small for that distance (a white strip on a box 1 m away)
    depth[50:70, 500:510] = 1.0
    assert standing_card(depth, [500, 50, 510, 70], fy, fy) is False
    assert standing_card(depth, [400, 10, 440, 60], fy, fy) is None             # no depth: no verdict


@pytest.fixture(scope='module')
def recognizer():
    from sar_mission.core.card_recognizer import CardRecognizer
    if not glob.glob(os.path.join(CARDS, '*.png')):
        pytest.skip('reference cards not found')
    return CardRecognizer(CARDS)


def _scene(recognizer, top):
    """Grey floor-ish frame with the THREAT reference card pasted with its top edge at row `top`."""
    import cv2
    ref = cv2.imread(sorted(glob.glob(os.path.join(CARDS, 'THREAT_*.png')))[0])
    card = cv2.resize(ref, (60, 85), interpolation=cv2.INTER_AREA)
    img = np.full((360, 640, 3), (95, 105, 110), np.uint8)
    img[top:top + 85, 290:350] = card
    return img


def test_horizon_filter_keeps_cards_that_cross_it(recognizer):
    img = _scene(recognizer, 140)                 # spans rows 140-225, horizon at row 200
    flat = lambda u: 200.0          # noqa: E731
    found = recognizer.find_all(img, colour_regions=False, features=False, horizon=flat)
    assert any(r.cls == 'THREAT' for r in found)


def test_horizon_filter_drops_outlines_wholly_below_it(recognizer):
    img = _scene(recognizer, 270)                 # rows 270-355: lying on the floor, by the geometry
    assert any(r.cls == 'THREAT' for r in recognizer.find_all(img, colour_regions=False, features=False))
    found = recognizer.find_all(img, colour_regions=False, features=False, horizon=lambda u: 200.0)
    assert not found


def test_backs_must_be_card_shaped():
    from sar_mission.core.card_recognizer import _back_shaped
    square = np.float32([[0, 0], [50, 0], [50, 50], [0, 50]])
    upright = np.float32([[0, 0], [40, 0], [40, 56], [0, 56]])
    sliver = np.float32([[0, 0], [10, 0], [10, 60], [0, 60]])
    assert _back_shaped(upright)
    assert not _back_shaped(square)              # box faces, square floor patches (7 Dec)
    assert not _back_shaped(sliver)


def test_fallback_switches(recognizer):
    """colour_regions / features off: same reads where an outline is found, and never a new class."""
    img = _scene(recognizer, 140)
    a = [r.cls for r in recognizer.find_all(img) if not r.back]
    b = [r.cls for r in recognizer.find_all(img, colour_regions=False, features=False) if not r.back]
    assert a == b == ['THREAT']



def test_card_on_the_floor_line_is_found(recognizer):
    """8 Dec, a frame from the car's camera (640 x 360): a SAFE card (green star) 3 m away standing where
    the floor meets the white wall, ~38 px tall. Its outline is lost against the wall and its figure
    merges with the dark floor line into one wide ink blob, so the region search skipped it; with the
    line cut away (band_cut) it is found and read."""
    import cv2
    img = cv2.imread(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'car_frames',
                                  'safe_green_3m_floor_line_1208.jpg'))
    old = recognizer.band_cut
    try:
        recognizer.band_cut = False
        before = [r.cls for r in recognizer.find_all(img, features=False) if not r.back]
        recognizer.band_cut = True
        after = [r.cls for r in recognizer.find_all(img, features=False) if not r.back]
    finally:
        recognizer.band_cut = old
    assert 'SAFE' not in before
    assert after == ['SAFE']


def test_coarse_region_search_finds_the_card(recognizer):
    """9 Dec: the region search (locate) at 0.75 size, best 2 hits, on a real car frame (SAFE, 3 m)."""
    import cv2
    img = cv2.imread(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'car_frames',
                                  'safe_green_3m_floor_line_1208.jpg'))
    box, card_h = [300.0, 175.0, 370.0, 245.0], 36.0          # around the card, as a depth proposal would be
    old = recognizer.locate_shrink, recognizer.locate_top
    try:
        recognizer.locate_shrink, recognizer.locate_top = 0.75, 2
        got = [r.cls for r in recognizer.classify_region(img, box, card_h=card_h) if not r.back]
    finally:
        recognizer.locate_shrink, recognizer.locate_top = old
    assert got == ['SAFE']


def test_board_detector_does_not_set_node_executor():
    # 9 Dec on the car: rclpy's Node.executor is a property that calls add_node on what it is given;
    # self.executor = ThreadPoolExecutor(...) raised and turned the card recognizer off
    import os
    import re
    src = open(os.path.join(os.path.dirname(__file__), '..', 'sar_mission', 'nodes', 'board_detector.py')).read()
    assert not re.search(r'self\.executor\b', src)
