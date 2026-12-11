import json

from sar_mission.core.perception import encode_detections, nearest_stamped


def test_nearest_stamped():
    h = [(10.0, 'a'), (10.25, 'b'), (10.5, 'c'), (11.0, 'd')]
    assert nearest_stamped(h, 10.3, 0.3) == 'b'
    assert nearest_stamped(h, 10.9, 0.3) == 'd'
    assert nearest_stamped(h, 12.0, 0.3) is None
    assert nearest_stamped([], 10.0, 0.3) is None


def test_image_stamp_in_the_message():
    d = json.loads(encode_detections(105.0, 'cam', [], 640, 360, image_stamp=100.5))
    assert d['stamp'] == 105.0 and d['image_stamp'] == 100.5
    assert 'image_stamp' not in json.loads(encode_detections(105.0, 'odom', []))
