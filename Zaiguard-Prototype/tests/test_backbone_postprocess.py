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


def test_preprocess_feeds_rgb():
    from inference.backbone import _preprocess
    bgr = np.zeros((32, 32, 3), np.uint8)
    bgr[..., 2] = 255                                  # pure red in OpenCV's BGR order
    blob, _, _ = _preprocess(bgr, (32, 32))
    assert blob[0, 0].min() == 1.0 and blob[0, 2].max() == 0.0   # red lands in channel 0


def test_scene_has_speed_and_motion():
    from core.packets import TrackBox
    from inference.backbone import _build_scene, _track_speeds

    def box(cx):
        return TrackBox(track_id=1, bbox=[cx - 5, 0, cx + 5, 10], bbox_norm=[0, 0, 0, 0], score=.9, class_id=0,
                        class_label="person", centroid=[cx, 5], centroid_norm=[0, 0], area_px=100, aspect_ratio=1.0)
    last: dict = {}
    assert _track_speeds(last, [box(100)], 10.0) == []      # first sighting: no speed yet
    speeds = _track_speeds(last, [box(130)], 10.5)          # 30 px in 0.5 s
    scene = _build_scene([box(130)], 100, 100, motion_score=7.5, speeds=speeds)
    assert scene.mean_speed_px_per_s == 60.0 and scene.frame_motion_score == 7.5
    _track_speeds(last, [], 11.0)
    assert last == {}                                       # gone tracks are forgotten


def test_yolov8_nothing_above_threshold_gives_empty_result():
    boxes, scores, labels = _postprocess_yolov8(yolo_raw([(320, 320, 50, 50, 0, 0.1)]), 1.0, 1.0, 0.4, 0.45)
    assert len(boxes) == len(scores) == len(labels) == 0


def test_backbone_thread_keeps_frame_order_and_uses_the_prepared_frame(monkeypatch):
    import queue
    import threading

    import inference.backbone as bb
    from core.config_loader import ThresholdConfig
    from core.packets import FramePacket

    class Session:
        seen = []

        def get_inputs(self):
            return [type("I", (), {"name": "images"})()]

        def run(self, _, feeds):
            self.seen.append(round(float(feeds["images"].max()) * 255))
            return [yolo_raw([(320, 320, 100, 200, 0, 0.9)])]

    monkeypatch.setattr(bb, "_build_session", lambda *a: Session())
    q_in, q_out, stop = queue.Queue(), queue.Queue(), threading.Event()
    b = bb.BackboneInference(q_in, q_out, ThresholdConfig(), stop)
    for i in range(1, 21):
        q_in.put(FramePacket(camera_id="c", frame_id=i, timestamp=i / 25, frame=np.full((36, 64, 3), i, np.uint8)))
    b.start()
    ids = [q_out.get(timeout=5).frame_id for _ in range(20)]
    stop.set()
    b.join(3)
    assert ids == Session.seen == list(range(1, 21))       # in order, each with its own pixels
    assert not b.is_alive()


def test_model_error_skips_the_frame_and_detection_continues(monkeypatch):
    import queue
    import threading

    import inference.backbone as bb
    from core.config_loader import ThresholdConfig
    from core.packets import FramePacket

    class Flaky:
        n = 0

        def get_inputs(self):
            return [type("I", (), {"name": "images"})()]

        def run(self, _, feeds):
            Flaky.n += 1
            if Flaky.n == 2:
                raise RuntimeError("GPU hiccup")
            return [yolo_raw([])]

    monkeypatch.setattr(bb, "_build_session", lambda *a: Flaky())
    q_in, q_out, stop = queue.Queue(), queue.Queue(), threading.Event()
    b = bb.BackboneInference(q_in, q_out, ThresholdConfig(), stop)
    for i in range(1, 6):
        frame = None if i == 4 else np.zeros((36, 64, 3), np.uint8)      # 4th frame is broken
        q_in.put(FramePacket(camera_id="c", frame_id=i, timestamp=i / 25, frame=frame))
    b.start()
    ids = [q_out.get(timeout=5).frame_id for _ in range(3)]
    alive = b.is_alive()
    stop.set()
    b.join(3)
    assert ids == [1, 3, 5] and alive and b._failed == 2
