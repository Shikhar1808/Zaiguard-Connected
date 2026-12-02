"""
tests/test_road_accident.py

RoadAccidentClassifier: buffering, stride, hit window, cooldown, alert shape,
and Alert Engine mapping. A fake ONNX session stands in for the model.
"""

from __future__ import annotations

import time
from collections import deque
from pathlib import Path

import numpy as np
import pytest

from classifiers.road_accident import RoadAccidentClassifier, deceleration, preprocess_clip
from core.config_loader import ThresholdConfig
from core.packets import ConfirmedAlert, SceneFeatures, TrackBox, TrackPacket
from postproc.alert_engine_client import AlertEngineClient

MODEL = Path(__file__).resolve().parent.parent / "models" / "crash_type_model.onnx"


class FakeSession:
    def __init__(self, logits):
        self.logits = np.array(logits, dtype=np.float32)
        self.calls = 0
        self.last_shape = None

    def run(self, _, feeds):
        self.calls += 1
        self.last_shape = feeds["clip"].shape
        return [self.logits[None]]


def make_clf(logits=None, **over) -> RoadAccidentClassifier:
    cfg = ThresholdConfig(**{"accident_clip_len": 4, "accident_cooldown_s": 999.0, **over})
    clf = RoadAccidentClassifier(cfg, model_path="missing.onnx", camera_labels={"cam_01": "Road"})
    clf._session = FakeSession(logits) if logits is not None else None
    return clf


def car(tid: int, x: float, size: int = 40) -> TrackBox:
    x1 = int(x)
    return TrackBox(track_id=tid, bbox=[x1, 100, x1 + size, 100 + size], bbox_norm=[0, 0, .1, .1],
                    score=.9, class_id=2, class_label="car", centroid=[x1 + size // 2, 120],
                    centroid_norm=[.1, .1], area_px=size * size, aspect_ratio=1.0)


def make_packet(i: int, tracks, cam: str = "cam_01") -> TrackPacket:
    return TrackPacket(camera_id=cam, frame_id=i, timestamp=1000.0 + i * 0.04,
                       frame=np.zeros((480, 640, 3), np.uint8), frame_shape=[480, 640, 3],
                       tracks=tracks, scene_features=SceneFeatures(track_count=len(tracks), person_count=0))


def crash_frames(n_move=12, n_stop=10):
    """Car 1 drives right at 5 px/frame (125 px/s ≈ 3 box sizes/s) into parked car 2, then stops."""
    frames = []
    for i in range(n_move + n_stop):
        x = 300 + 5 * min(i, n_move)              # contact from ~frame 6 (box 40 px, car 2 at x=360)
        frames.append([car(1, x), car(2, 360)])
    return frames


def collect(clf, frames, cam="cam_01"):
    """Synchronous run: trigger on the pipeline thread, type the job immediately."""
    return [clf.label(job) for i, tr in enumerate(frames)
            if (job := clf.trigger(make_packet(i, tr, cam)))]


RE = [-5.0, 5.0, 0.0, 0.0, 0.0]     # → rear_end


def test_preprocess_shape_and_norm():
    x = preprocess_clip([np.full((224, 224, 3), 255, np.uint8)] * 3)
    assert x.shape == (1, 3, 3, 224, 224) and x.dtype == np.float32
    assert np.allclose(x[0, 0, :, 0, 0], (1 - np.array([.485, .456, .406])) / np.array([.229, .224, .225]), atol=1e-5)


def test_deceleration_measures_braking_in_box_sizes():
    q = deque([(t * 0.04, 100 + 5 * min(t, 8), 0, 40) for t in range(16)], maxlen=16)
    assert deceleration(q, 0.5) == 1.0                 # moving ~3 sizes/s, then stopped
    still = deque([(t * 0.04, 100, 0, 40) for t in range(16)])
    assert deceleration(still, 0.5) == 0.0             # never moving → no braking
    assert deceleration(deque(list(q)[:5]), 0.5) == 0.0   # too few samples


def test_crash_fires_once_with_type_and_vehicles():
    clf = make_clf(RE)
    alerts = collect(clf, crash_frames())
    assert len(alerts) == 1                            # then cooldown
    a = alerts[0]
    assert a.event_type == "road_accident" and a.track_id == -1
    assert a.extra["crash_type"] == "rear_end" and a.extra["involved_ids"] == [1, 2]
    assert a.confidence >= 0.6 and a.meta.camera_label == "Road"
    assert a.meta.bbox[0] >= 300 and a.meta.bbox[2] == 400    # union of the two cars, not full frame
    assert clf._session.last_shape == (1, 4, 3, 224, 224)


def test_normal_traffic_does_not_fire():
    clf = make_clf(RE)
    # two cars driving side by side, touching, never braking
    frames = [[car(1, 100 + 5 * i), car(2, 130 + 5 * i)] for i in range(30)]
    assert collect(clf, frames) == [] and clf._session.calls == 0
    # a car braking alone (traffic light) — no contact
    frames = [[car(3, 100 + 5 * min(i, 10)), car(4, 500)] for i in range(30)]
    assert collect(clf, frames) == []


def test_without_model_type_is_unknown():
    clf = make_clf(None)
    a = collect(clf, crash_frames())[0]
    assert a.extra["crash_type"] == "unknown" and "class_probs" not in a.extra


def test_classify_returns_worker_alerts():
    clf = make_clf(None)
    clf.setup()                                        # starts the worker; missing model file is fine
    clf._session = FakeSession(RE)
    out = []
    for i, tr in enumerate(crash_frames()):
        out += clf.classify(make_packet(i, tr))
    for _ in range(50):
        if out:
            break
        time.sleep(0.05)
        out += clf.classify(make_packet(99, []))
    clf.teardown()
    assert len(out) == 1 and out[0].extra["crash_type"] == "rear_end"


def test_alert_engine_mapping():
    c = collect(make_clf(RE), crash_frames())[0]
    confirmed = ConfirmedAlert(alert_id="x" * 36, camera_id=c.camera_id, timestamp=c.timestamp,
                               ts_iso="t", event_type=c.event_type, track_id=c.track_id,
                               confidence=c.confidence, meta=c.meta, extra=c.extra)
    payload = AlertEngineClient()._map_to_raw_event(confirmed)
    assert payload["pipeline"] == "accident"
    assert payload["involved_ids"] == [1, 2]
    assert payload["pipeline_features"]["crash_type"] == "rear_end"


@pytest.mark.skipif(not MODEL.exists(), reason="crash_type_model.onnx not present")
def test_real_model_types_a_triggered_crash():
    clf = RoadAccidentClassifier(ThresholdConfig(accident_cooldown_s=999.0), model_path=str(MODEL))
    clf.setup()
    assert clf._session is not None
    frames = [[car(1, 300)], ] * 20 + crash_frames()
    alerts = collect(clf, frames)
    clf.teardown()
    assert len(alerts) == 1
    probs = alerts[0].extra["class_probs"]
    assert set(probs) == {"sideswipe", "rear_end", "single", "head_on", "t_bone"}
    assert abs(sum(probs.values()) - 1) < 1e-3


def test_cars_already_touching_then_braking_is_traffic_not_a_crash():
    clf = make_clf(RE)
    # bumper to bumper on screen from the start, one brakes → queue, not a new impact
    frames = [[car(1, 300 + 5 * min(i, 12)), car(2, 330 + 5 * min(i, 12))] for i in range(30)]
    assert collect(clf, frames) == []


def test_no_trigger_before_type_clip_is_full():
    clf = make_clf(RE, accident_clip_len=64)          # buffer never fills in 22 frames
    assert collect(clf, crash_frames()) == []
    assert clf._last_alert == {}                       # cooldown not burnt either
