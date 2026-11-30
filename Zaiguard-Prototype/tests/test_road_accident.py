"""
tests/test_road_accident.py

RoadAccidentClassifier: buffering, stride, hit window, cooldown, alert shape,
and Alert Engine mapping. A fake ONNX session stands in for the model.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from classifiers.road_accident import RoadAccidentClassifier, preprocess_clip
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


def make_clf(logits, **over) -> tuple[RoadAccidentClassifier, FakeSession]:
    cfg = ThresholdConfig(**{
        "accident_clip_len": 4, "accident_stride": 2, "accident_score": 0.6,
        "accident_window": 3, "accident_min_hits": 2, "accident_cooldown_s": 0.0,
        **over,
    })
    clf = RoadAccidentClassifier(cfg, model_path="missing.onnx", camera_labels={"cam_01": "Road"})
    clf._session = FakeSession(logits)
    clf.ready.set()
    return clf, clf._session


def make_packet(i: int, cam: str = "cam_01") -> TrackPacket:
    car = TrackBox(track_id=7, bbox=[0, 0, 10, 10], bbox_norm=[0, 0, .1, .1], score=.9,
                   class_id=2, class_label="car", centroid=[5, 5], centroid_norm=[.05, .05],
                   area_px=100, aspect_ratio=1.0)
    return TrackPacket(camera_id=cam, frame_id=i, timestamp=1000.0 + i,
                       frame=np.zeros((48, 64, 3), np.uint8), frame_shape=[48, 64, 3],
                       tracks=[car], scene_features=SceneFeatures(track_count=1, person_count=0))


CRASH = [-5.0, 5.0, 0.0, 0.0, 0.0]     # p(no_crash) ≈ 0 → crash_type_1
CALM  = [5.0, -5.0, -5.0, -5.0, -5.0]  # p(no_crash) ≈ 1


def run(clf, n, cam="cam_01"):
    out = []
    for i in range(n):
        out += clf.classify(make_packet(i, cam))
    return out


def test_preprocess_shape_and_norm():
    x = preprocess_clip([np.full((224, 224, 3), 255, np.uint8)] * 3)
    assert x.shape == (1, 3, 3, 224, 224) and x.dtype == np.float32
    assert np.allclose(x[0, 0, :, 0, 0], (1 - np.array([.485, .456, .406])) / np.array([.229, .224, .225]), atol=1e-5)


def test_waits_for_full_clip_and_stride():
    clf, sess = make_clf(CALM)
    run(clf, 3)
    assert sess.calls == 0                  # buffer not full
    run(clf, 5)                             # 8 frames total, stride 2 → inferences at 4, 6, 8
    assert sess.calls == 3
    assert sess.last_shape == (1, 4, 3, 224, 224)


def test_no_alert_when_calm():
    clf, _ = make_clf(CALM)
    assert run(clf, 20) == []


def test_fires_after_min_hits_then_cooldown():
    clf, _ = make_clf(CRASH, accident_cooldown_s=999)
    alerts = run(clf, 20)
    assert len(alerts) == 1                 # second hit fires, cooldown blocks the rest
    a = alerts[0]
    assert a.event_type == "road_accident" and a.track_id == -1
    assert a.confidence > 0.99
    assert a.extra["crash_type"] == "crash_type_1"
    assert a.extra["involved_ids"] == [7]
    assert a.meta.bbox == [0, 0, 64, 48] and a.meta.camera_label == "Road"


def test_camera_filter():
    clf, sess = make_clf(CRASH)
    clf.cameras = {"other"}
    assert run(clf, 20) == [] and sess.calls == 0


def test_disabled_without_model():
    clf = RoadAccidentClassifier(ThresholdConfig(), model_path="missing.onnx")
    clf.setup()
    assert clf.ready.is_set() and clf.classify(make_packet(0)) == []


def test_alert_engine_mapping():
    clf, _ = make_clf(CRASH)
    c = run(clf, 20)[0]
    confirmed = ConfirmedAlert(alert_id="x" * 36, camera_id=c.camera_id, timestamp=c.timestamp,
                               ts_iso="t", event_type=c.event_type, track_id=c.track_id,
                               confidence=c.confidence, meta=c.meta, extra=c.extra)
    payload = AlertEngineClient()._map_to_raw_event(confirmed)
    assert payload["pipeline"] == "accident"
    assert payload["involved_ids"] == [7]
    assert payload["pipeline_features"]["crash_type"] == "crash_type_1"


@pytest.mark.skipif(not MODEL.exists(), reason="crash_type_model.onnx not present")
def test_real_model_runs():
    clf = RoadAccidentClassifier(ThresholdConfig(), model_path=str(MODEL))
    clf.setup()
    assert clf._session is not None
    for i in range(32):
        clf.classify(make_packet(i))
    probs = clf._infer("cam_01")
    assert probs.shape == (5,) and abs(probs.sum() - 1) < 1e-4
