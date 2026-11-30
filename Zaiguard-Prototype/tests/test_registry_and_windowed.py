"""
tests/test_registry_and_windowed.py

Classifier registry (enable flags, engine pipeline names) and the shared
WindowedClassifier base that violence / road_accident build on.
"""

from __future__ import annotations

import time

import numpy as np

from classifiers.registry import REGISTRY, build_classifiers, engine_pipeline_for, is_enabled
from classifiers.road_accident import RoadAccidentClassifier
from classifiers.violence import ViolenceClassifier
from classifiers.windowed import Observation, WindowedClassifier
from core.config_loader import AppConfig, CameraConfig, ThresholdConfig
from core.packets import SceneFeatures, TrackBox, TrackPacket


def _cfg(**flags) -> AppConfig:
    ext = {"classifiers": {k: {"enabled": v} for k, v in flags.items()},
           "federated": {"use_head": False}}
    return AppConfig(cameras=[CameraConfig(camera_id="c1", source="x")], extensions=ext)


def _packet(track_id: int = 1) -> TrackPacket:
    t = TrackBox(track_id=track_id, bbox=[10, 10, 60, 120], bbox_norm=[.01, .02, .1, .25],
                 score=0.9, class_id=0, class_label="person", centroid=[35, 65],
                 centroid_norm=[.05, .13], area_px=5500, aspect_ratio=0.45)
    return TrackPacket(camera_id="c1", frame_id=1, timestamp=time.time(),
                       frame=np.zeros((480, 640, 3), np.uint8), frame_shape=[480, 640, 3],
                       tracks=[t], scene_features=SceneFeatures(track_count=1, person_count=1))


def test_registry_maps_prototype_names_to_engine_pipelines():
    assert engine_pipeline_for("unauth_access") == "unauth_access"
    assert engine_pipeline_for("dog_attack") == "dog_attack"
    assert engine_pipeline_for("violence") == "violence"
    assert engine_pipeline_for("road_accident") == "accident"
    assert engine_pipeline_for("something_new") == "something_new"


def test_default_enabled_set():
    cfg = AppConfig(cameras=[CameraConfig(camera_id="c1", source="x")],
                    extensions={"federated": {"use_head": False}})
    enabled = {s.event_type for s in REGISTRY.values() if is_enabled(s, cfg)}
    assert enabled == {"unauth_access", "dog_attack"}


def test_enable_flags_build_violence_and_road():
    built = build_classifiers(_cfg(unauth_access=False, dog_attack=False,
                                   violence=True, road_accident=True))
    assert {type(c) for c in built} == {ViolenceClassifier, RoadAccidentClassifier}


def test_model_classifiers_stay_silent_without_model_files():
    for clf in (ViolenceClassifier(ThresholdConfig(), "missing.onnx", "missing.onnx", "m.npy", "s.npy"),
                RoadAccidentClassifier(ThresholdConfig(), model_path="missing.onnx")):
        clf.setup()
        assert clf.ready.is_set()
        assert all(clf.classify(_packet()) == [] for _ in range(40))
        clf.teardown()


class _Always(WindowedClassifier):
    event_type = "violence"

    def evaluate(self, packet):
        return [Observation(track=t, in_violation=True, confidence=0.93,
                            extra={"why": "test"}) for t in packet.tracks]


def test_windowed_reads_prefixed_config_and_fires_after_full_window():
    cfg = ThresholdConfig(violence_min_frames=3, violence_score=0.6, violence_cooldown_s=60)
    clf = _Always(cfg)
    assert (clf.window_size, clf.score_threshold, clf.cooldown_s) == (3, 0.6, 60.0)
    out = [clf.classify(_packet()) for _ in range(3)]
    assert [len(o) for o in out] == [0, 0, 1]
    cand = out[2][0]
    assert cand.event_type == "violence" and cand.confidence == 0.93
    assert cand.meta.severity == "critical" and cand.extra == {"why": "test"}
    assert len(cand.embeddings.spatial_embedding) == 6 and len(cand.embeddings.temporal_embedding) == 4


def test_windowed_cooldown_blocks_repeat():
    clf = _Always(ThresholdConfig(violence_min_frames=2, violence_cooldown_s=60))
    fired = sum(len(clf.classify(_packet())) for _ in range(10))
    assert fired == 1
