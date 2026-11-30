"""
tests/test_backbone_postprocess.py

YOLOv8 output decoding: box scaling back to frame pixels and per-class NMS.
"""

import numpy as np

from inference.backbone import _postprocess_yolov8


def yolo_raw(dets, n_classes=80):
    """dets: list of (cx, cy, w, h, class_id, score) in 640×640 model space → [1, 4+C, N]."""
    raw = np.zeros((1, 4 + n_classes, len(dets)), dtype=np.float32)
    for i, (cx, cy, w, h, cls, sc) in enumerate(dets):
        raw[0, :4, i] = [cx, cy, w, h]
        raw[0, 4 + cls, i] = sc
    return raw


def test_box_scaled_once_to_frame_pixels():
    # 640×360 frame resized to 640×640 → sx=1.0, sy=0.5625
    raw = yolo_raw([(320, 320, 100, 200, 0, 0.9)])
    boxes, scores, labels = _postprocess_yolov8(raw, 1.0, 360 / 640, 0.4, 0.45)
    assert len(boxes) == 1
    np.testing.assert_allclose(boxes[0], [270, 220 * 0.5625, 370, 420 * 0.5625], atol=1e-3)
    assert labels[0] == 0 and abs(scores[0] - 0.9) < 1e-6


def test_nms_keeps_separate_boxes_and_merges_overlaps():
    raw = yolo_raw([
        (100, 100, 50, 50, 0, 0.9),
        (102, 101, 50, 50, 0, 0.8),   # overlaps the first → suppressed
        (400, 400, 50, 50, 0, 0.7),   # far away → kept
        (100, 100, 50, 50, 2, 0.6),   # same place, other class → kept
        (500, 500, 50, 50, 0, 0.1),   # below conf → dropped
    ])
    boxes, scores, labels = _postprocess_yolov8(raw, 1.0, 1.0, 0.4, 0.45)
    assert sorted(zip(labels.tolist(), [round(float(s), 2) for s in scores])) == [(0, 0.7), (0, 0.9), (2, 0.6)]
