"""
tests/test_dog_threat.py

Unit and integration tests for the DogThreatClassifier.
Verifies behavioral kinematics (acceleration & thrashing), spatial overlap,
sliding window filtering, and cooldown logic.
"""

from __future__ import annotations

import time
import pytest
import numpy as np

from classifiers.dog_threat import DogThreatClassifier
from core.config_loader import ThresholdConfig
from core.packets import SceneFeatures, TrackBox, TrackPacket


def make_track(
    track_id: int,
    class_label: str,
    bbox: list[int],
    score: float = 0.90,
    class_id: int | None = None,
) -> TrackBox:
    x1, y1, x2, y2 = bbox
    w = max(x2 - x1, 1)
    h = max(y2 - y1, 1)
    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
    if class_id is None:
        class_id = 0 if class_label == "person" else 16
    return TrackBox(
        track_id=track_id,
        bbox=bbox,
        bbox_norm=[x1 / 640.0, y1 / 480.0, x2 / 640.0, y2 / 480.0],
        score=score,
        class_id=class_id,
        class_label=class_label,
        centroid=[cx, cy],
        centroid_norm=[cx / 640.0, cy / 480.0],
        area_px=w * h,
        aspect_ratio=round(w / float(h), 3),
    )


def make_packet(
    camera_id: str = "cam_01",
    frame_id: int = 1,
    tracks: list[TrackBox] | None = None,
) -> TrackPacket:
    t_list = tracks or []
    n_persons = sum(1 for t in t_list if t.class_label == "person")
    return TrackPacket(
        camera_id=camera_id,
        frame_id=frame_id,
        timestamp=time.time(),
        frame=np.zeros((480, 640, 3), dtype=np.uint8),
        frame_shape=[480, 640, 3],
        tracks=t_list,
        scene_features=SceneFeatures(
            track_count=len(t_list),
            person_count=n_persons,
        ),
    )


class TestDogThreatClassifier:

    def test_setup_and_ready(self):
        cfg = ThresholdConfig()
        clf = DogThreatClassifier(cfg)
        assert not clf.ready.is_set()
        clf.setup()
        assert clf.ready.is_set()
        assert clf.event_type == "dog_attack"

    def test_calm_dog_no_human_no_alert(self):
        clf = DogThreatClassifier(ThresholdConfig())
        clf.setup()

        # Dog moves smoothly, no humans around
        for f in range(1, 10):
            dog = make_track(track_id=1, class_label="dog", bbox=[100 + f * 2, 100, 150 + f * 2, 140])
            packet = make_packet(frame_id=f, tracks=[dog])
            alerts = clf.classify(packet)
            assert len(alerts) == 0

    def test_fast_dog_no_human_overlap_no_alert(self):
        clf = DogThreatClassifier(ThresholdConfig())
        clf.setup()

        # Dog accelerates fast but human is far away (no overlap)
        human = make_track(track_id=2, class_label="person", bbox=[400, 300, 480, 450])
        for f in range(1, 10):
            # Rapid lunge/acceleration in dog coordinates
            shift = f * f * 20
            dog = make_track(track_id=1, class_label="dog", bbox=[10 + shift, 50, 60 + shift, 90])
            packet = make_packet(frame_id=f, tracks=[dog, human])
            alerts = clf.classify(packet)
            assert len(alerts) == 0

    def test_dog_human_overlap_calm_no_alert(self):
        clf = DogThreatClassifier(ThresholdConfig())
        clf.setup()

        # Dog and human overlap, but dog is walking slowly (no high acceleration or thrashing)
        for f in range(1, 10):
            human = make_track(track_id=2, class_label="person", bbox=[100, 100, 180, 250])
            dog = make_track(track_id=1, class_label="dog", bbox=[110 + f, 120, 160 + f, 160])
            packet = make_packet(frame_id=f, tracks=[dog, human])
            alerts = clf.classify(packet)
            assert len(alerts) == 0

    def test_dog_lunge_with_human_overlap_triggers_alert(self):
        cfg = ThresholdConfig(dog_attack_accel_threshold=10.0, dog_attack_min_frames=3)
        clf = DogThreatClassifier(cfg)
        clf.setup()

        human = make_track(track_id=2, class_label="person", bbox=[200, 200, 280, 350])
        alerts_received = []

        # Feed consecutive frames with accelerating lunge into human bounding box
        positions = [
            [50, 200, 100, 240],    # frame 1 (far)
            [80, 200, 130, 240],    # frame 2 (dx=30, v=30)
            [150, 200, 200, 240],   # frame 3 (dx=70, v=70, a=40) -> overlaps human!
            [210, 200, 260, 240],   # frame 4 (in overlap)
            [215, 200, 265, 240],   # frame 5 (in overlap)
        ]

        for f, box in enumerate(positions, start=1):
            dog = make_track(track_id=1, class_label="dog", bbox=box)
            packet = make_packet(frame_id=f, tracks=[dog, human])
            alerts = clf.classify(packet)
            if alerts:
                alerts_received.extend(alerts)

        assert len(alerts_received) >= 1
        candidate = alerts_received[0]
        assert candidate.event_type == "dog_attack"
        assert candidate.track_id == 1
        assert candidate.confidence >= 0.50
        assert candidate.extra["overlap"] is True
        assert candidate.extra["risk_score"] > 0

    def test_dog_thrashing_aspect_ratio_variance_triggers_alert(self):
        cfg = ThresholdConfig(dog_attack_ar_var_threshold=0.04, dog_attack_min_frames=3)
        clf = DogThreatClassifier(cfg)
        clf.setup()

        human = make_track(track_id=2, class_label="person", bbox=[200, 200, 300, 350])
        alerts_received = []

        # Dog thrashing / erratic shape change inside overlap box
        boxes = [
            [210, 210, 290, 240],  # wide w=80, h=30, ar=2.66
            [210, 210, 230, 300],  # tall w=20, h=90, ar=0.22
            [210, 210, 290, 240],  # wide w=80, h=30, ar=2.66
            [210, 210, 230, 300],  # tall w=20, h=90, ar=0.22
        ]

        for f, box in enumerate(boxes, start=1):
            dog = make_track(track_id=1, class_label="dog", bbox=box)
            packet = make_packet(frame_id=f, tracks=[dog, human])
            alerts = clf.classify(packet)
            if alerts:
                alerts_received.extend(alerts)

        assert len(alerts_received) >= 1
        assert alerts_received[0].event_type == "dog_attack"

    def test_cooldown_prevents_duplicate_bursts(self):
        cfg = ThresholdConfig(dog_attack_accel_threshold=5.0, dog_attack_min_frames=2, dog_attack_cooldown_s=10.0)
        clf = DogThreatClassifier(cfg)
        clf.setup()

        human = make_track(track_id=2, class_label="person", bbox=[200, 200, 300, 350])

        # Generate attack alert
        boxes = [
            [50, 200, 100, 240],
            [100, 200, 150, 240],
            [210, 200, 260, 240],
            [215, 200, 265, 240],
        ]
        fire_count = 0
        for f, box in enumerate(boxes, start=1):
            dog = make_track(track_id=1, class_label="dog", bbox=box)
            packet = make_packet(frame_id=f, tracks=[dog, human])
            alerts = clf.classify(packet)
            fire_count += len(alerts)

        # Should only fire once despite multiple qualifying frames due to cooldown
        assert fire_count == 1
