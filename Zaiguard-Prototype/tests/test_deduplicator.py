"""
tests/test_deduplicator.py

Per-event-type gates (confidence + global cooldown) and snapshot saving.
"""

import queue
import threading
import time

import numpy as np

from core.config_loader import ThresholdConfig
from core.packets import AlertCandidate, AlertMeta, SceneFeatures, ThresholdVerdict
from postproc.deduplicator import Deduplicator


def candidate(event_type: str, conf: float, cam: str = "cam_01") -> AlertCandidate:
    verdict = ThresholdVerdict(window_size=3, frames_in_violation=3, frames_evaluated=3, raw_score=conf,
                               threshold=0.5, passed=True, cooldown_active=False,
                               camera_restricted=False, schedule_summary="n/a")
    meta = AlertMeta(bbox=[10, 10, 50, 50], bbox_norm=[0, 0, .1, .1], centroid=[30, 30], centroid_norm=[.1, .1],
                     area_px=1600, aspect_ratio=1.0, wall_time="02:00:00", hour_of_day=2, day_of_week="Monday",
                     schedule_summary="n/a", violation_history=[True] * 3, threshold_verdict=verdict,
                     scene=SceneFeatures(track_count=1, person_count=1), class_label="x",
                     detection_score=conf, camera_id=cam, camera_label=cam)
    c = AlertCandidate(camera_id=cam, frame_id=1, timestamp=time.time(), event_type=event_type,
                       track_id=1, confidence=conf, meta=meta)
    object.__setattr__(c, "_frame", np.zeros((100, 100, 3), np.uint8))
    return c


def run_dedup(cands, tmp_path, **cfg):
    q_in, q_out = queue.Queue(), queue.Queue()
    for c in cands:
        q_in.put(c)
    stop = threading.Event()
    d = Deduplicator(q_in, q_out, stop, ThresholdConfig(**cfg), output_dir=str(tmp_path))
    d.start()
    deadline = time.time() + 3
    while not q_in.empty() and time.time() < deadline:
        time.sleep(0.02)
    time.sleep(0.1)
    stop.set()
    d.join(2)
    return [q_out.get() for _ in range(q_out.qsize())]


def test_gates_are_per_event_type(tmp_path):
    out = run_dedup(
        [candidate("road_accident", 0.55), candidate("road_accident", 0.65), candidate("unauth_access", 0.55)],
        tmp_path,
        accident_min_confidence=0.60, unauth_min_confidence=0.50,
        accident_global_cooldown_s=0.0, unauth_global_cooldown_s=0.0,
    )
    assert [(a.event_type, a.confidence) for a in out] == [("road_accident", 0.65), ("unauth_access", 0.55)]


def test_global_cooldown_uses_event_type_setting(tmp_path):
    out = run_dedup(
        [candidate("road_accident", 0.9), candidate("road_accident", 0.9), candidate("unauth_access", 0.9)],
        tmp_path,
        accident_global_cooldown_s=60.0, unauth_global_cooldown_s=0.0,
    )
    assert [a.event_type for a in out] == ["road_accident", "unauth_access"]   # 2nd accident in cooldown


def test_evidence_paths_are_fixed_in_dated_folder(tmp_path):
    # EvidenceRecorder writes the files later; the alert already carries their paths
    out = run_dedup([candidate("unauth_access", 0.9)], tmp_path, unauth_global_cooldown_s=0.0)
    a = out[0]
    day = time.strftime("%Y-%m-%d")                 # date folder → StorageCleanup can delete it
    assert a.snapshot_path == f"clips/{day}/{a.alert_id}/snapshot.jpg"
    assert a.clip_path.startswith(f"clips/{day}/{a.alert_id}/clip")
