"""
tests/test_violence.py

ViolenceClassifier: pose decoding (letterbox undo), the ported features,
the run-of-4 rule + cooldown, ID matching, and the non-blocking worker.
Pose and GRU are faked; the real-model check runs on sample videos separately.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pytest

from classifiers.violence import ViolenceClassifier, decode_pose, letterbox, longest_run
from classifiers.violence_features import extract_frame_features
from core.config_loader import ThresholdConfig
from core.packets import SceneFeatures, TrackBox, TrackPacket

MODELS = Path(__file__).resolve().parent.parent / "models"


def person(tid, x1, y1, x2, y2) -> TrackBox:
    return TrackBox(track_id=tid, bbox=[x1, y1, x2, y2], bbox_norm=[0, 0, 0, 0], score=.9,
                    class_id=0, class_label="person", centroid=[(x1 + x2) // 2, (y1 + y2) // 2],
                    centroid_norm=[0, 0], area_px=(x2 - x1) * (y2 - y1), aspect_ratio=1.0)


def packet(i, tracks, cam="cam_01") -> TrackPacket:
    return TrackPacket(camera_id=cam, frame_id=i, timestamp=1000.0 + i,
                       frame=np.zeros((200, 400, 3), np.uint8), frame_shape=[200, 400, 3],
                       tracks=tracks, scene_features=SceneFeatures(track_count=len(tracks), person_count=len(tracks)))


def skeleton(x, top=0.0, height=100.0) -> np.ndarray:
    """17 confident keypoints in a vertical line at x, spanning `height` px."""
    return np.array([[x, top + height * k / 16, 1.0] for k in range(17)], np.float32)


# ── pose decoding ────────────────────────────────────────────────────────────

def test_letterbox_and_decode_map_back_to_frame_pixels():
    frame = np.zeros((100, 200, 3), np.uint8)       # 2:1 → padded top/bottom
    blob, r, left, top = letterbox(frame, 64)
    assert blob.shape == (1, 3, 64, 64) and (r, left, top) == (0.32, 0, 16)

    raw = np.zeros((1, 56, 2), np.float32)
    raw[0, :5, 0] = [32, 32, 16, 16, 0.9]           # kept
    raw[0, 5::3, 0], raw[0, 6::3, 0], raw[0, 7::3, 0] = 32, 32, 0.8
    raw[0, :5, 1] = [10, 10, 4, 4, 0.1]             # below conf
    dets = decode_pose(raw, r, left, top, conf=0.25)
    assert len(dets) == 1
    box, kp = dets[0]
    assert box == [75, 25, 125, 75]                  # (32±8 - 0)/0.32 , (32±8 - 16)/0.32
    np.testing.assert_allclose(kp[0], [100, 50, 0.8], rtol=1e-5)


# ── ported features ──────────────────────────────────────────────────────────

def test_features_velocity_distance_and_closing():
    f0, st = extract_frame_features({1: skeleton(100), 2: skeleton(200)}, {})
    assert f0[0] == 2 and f0[1] == 1                 # 2 people, 1 close pair (dist 1.0 < 2.0)
    assert f0[2] == pytest.approx(1.0) and f0[3] == 0.0   # no previous frame → no velocity
    f1, _ = extract_frame_features({1: skeleton(110), 2: skeleton(200)}, st)
    assert f1[3] == pytest.approx(0.05)              # torso: (10/100 + 0) / 2
    assert f1[7] == pytest.approx(0.1)               # closing: 1.0 → 0.9
    assert f1[9] == pytest.approx(0.1)               # asymmetry: |0.1 - 0|
    empty, st = extract_frame_features({}, st)
    assert empty.tolist() == [0, 0, 2.0, 0, 0, 0, 0, 0, 0, 0] and st == {}   # min_dist defaults to PROXIMITY_THRESH


def test_longest_run():
    assert longest_run([True, True, False, True, True, True]) == 3
    assert longest_run([]) == 0


# ── classifier logic (fake pose + GRU) ──────────────────────────────────────

def make_clf(probs, **over) -> ViolenceClassifier:
    cfg = ThresholdConfig(**{"violence_cooldown_s": 60.0, **over})
    clf = ViolenceClassifier(cfg, "m", "p", "mean", "std")
    clf._gru = object()                              # "loaded"; predict is faked below
    seq = iter(probs)
    clf.predict = lambda window: (seq.__next__(), window.shape)[0]
    clf.detect_poses = lambda frame: [([90, 0, 110, 100], skeleton(100)), ([190, 0, 210, 100], skeleton(200)),
                                      ([300, 0, 320, 50], skeleton(310, height=50))]   # 3rd: no track
    return clf


def run_frames(clf, n, tracks):
    return [a for i in range(n) if (a := clf.process(packet(i, tracks)))]


def test_fires_after_four_consecutive_then_cooldown():
    tracks = [person(1, 90, 0, 110, 100), person(2, 190, 0, 210, 100)]
    clf = make_clf([0.2, 0.9, 0.9, 0.9, 0.8, 0.9, 0.9, 0.9, 0.9, 0.9])
    alerts = run_frames(clf, 31 + 10, tracks)
    assert len(alerts) == 1                          # 5th window = 4th positive in a row; then cooldown
    a = alerts[0]
    assert a.event_type == "violence" and a.track_id == -1 and a.confidence == 0.8
    assert a.extra["involved_ids"] == [1, 2]         # unmatched 3rd skeleton dropped
    assert a.meta.bbox == [90, 0, 210, 100]
    assert a.meta.threshold_verdict.frames_in_violation == 4


def test_no_alert_when_runs_are_broken():
    tracks = [person(1, 90, 0, 110, 100), person(2, 190, 0, 210, 100)]
    clf = make_clf([0.9, 0.9, 0.9, 0.1] * 3)
    assert run_frames(clf, 31 + 12, tracks) == []


def test_waits_for_a_frame_with_people_before_firing():
    tracks = [person(1, 90, 0, 110, 100), person(2, 190, 0, 210, 100)]
    clf = make_clf([0.9] * 20)
    empty = [a for i in range(36) if (a := clf.process(packet(i, [])))]
    assert empty == []                               # run is long enough, but nobody in frame
    a = clf.process(packet(36, tracks))
    assert a is not None and a.extra["involved_ids"] == [1, 2]


def test_pose_skipped_without_persons():
    clf = make_clf([0.1] * 5)
    clf.detect_poses = lambda frame: pytest.fail("pose must not run on frames without people")
    assert run_frames(clf, 36, []) == []


def test_classify_queues_and_returns_worker_alerts():
    tracks = [person(1, 90, 0, 110, 100), person(2, 190, 0, 210, 100)]
    clf = make_clf([0.9] * 500, violence_cooldown_s=0.0)
    import threading
    clf._worker = threading.Thread(target=clf._run, daemon=True)
    clf._worker.start()
    got = []
    for i in range(40):
        got += clf.classify(packet(i, tracks))
        time.sleep(0.005)
    deadline = time.monotonic() + 2
    while not got and time.monotonic() < deadline:
        got += clf.classify(packet(99, tracks))
        time.sleep(0.02)
    clf.teardown()
    assert got and got[0].event_type == "violence"


def test_disabled_when_files_missing():
    clf = ViolenceClassifier(ThresholdConfig(), "missing.onnx", "missing.onnx", "m.npy", "s.npy")
    clf.setup()
    assert clf.ready.is_set() and clf.classify(packet(0, [])) == []


@pytest.mark.skipif(not (MODELS / "violence_gru_combined_best.onnx").exists()
                    or not (MODELS / "feature_mean_combined.npy").exists(), reason="model files not present")
def test_real_gru_loads_and_scores():
    clf = ViolenceClassifier(ThresholdConfig(), *(str(MODELS / f) for f in (
        "violence_gru_combined_best.onnx", "yolo11s-pose.onnx",
        "feature_mean_combined.npy", "feature_std_combined.npy")))
    clf.setup()
    try:
        p = clf.predict(np.zeros((32, 10), np.float32))
        assert 0.0 <= p <= 1.0
    finally:
        clf.teardown()


def test_below_min_confidence_does_not_start_cooldown():
    tracks = [person(1, 90, 0, 110, 100), person(2, 190, 0, 210, 100)]
    clf = make_clf([0.52] * 6 + [0.9] * 6, violence_min_confidence=0.6)
    alerts = run_frames(clf, 31 + 12, tracks)
    assert len(alerts) == 1 and alerts[0].confidence == 0.9   # the weak run didn't block the strong one
