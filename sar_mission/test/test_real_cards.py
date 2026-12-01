"""Real ZED2 frames (squash court 30 Nov / 1 Dec, office 27 Nov): every card design, far (~70-110 px
tall, about 2-3 m) and near, and every star colour. File name = CLASS_design_far|near.jpg, and for SAFE
cards CLASS_star_... ; crops of the left camera image around the card."""
import glob
import os

import pytest

cv2 = pytest.importorskip('cv2')

from sar_mission.core.card_recognizer import CardRecognizer  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
FILES = sorted(glob.glob(os.path.join(HERE, 'data', 'real_cards', '*.jpg')))


@pytest.fixture(scope='module')
def rec():
    return CardRecognizer(os.path.join(HERE, '..', 'cards'))


@pytest.mark.parametrize('path', FILES, ids=[os.path.basename(f)[:-4] for f in FILES])
def test_real_card(rec, path):
    name = os.path.basename(path)[:-4].split('_')
    cls = name[0]
    found = [r for r in rec.find_all(cv2.imread(path)) if not r.back]
    assert found, 'no card found'
    assert all(r.cls == cls for r in found), [r.cls for r in found]
    if cls == 'SAFE':
        assert found[0].star == name[1]
