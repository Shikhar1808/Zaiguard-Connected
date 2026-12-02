"""
tests/test_evidence.py

Evidence + dashboard status, headless: deterministic paths, snapshot,
browser-playable clip, camera status JSON and thumbnails; plus the
deduplicator's generic per-event settings.
"""

from __future__ import annotations

import json
import queue
import threading
import time

import numpy as np

from core.config_loader import AppConfig, CameraConfig, CameraSchedule, ThresholdConfig
from core.packets import ConfirmedAlert
from postproc import evidence as ev
from postproc.deduplicator import Deduplicator


def _cfg(clip_format: str = "webm") -> AppConfig:
    return AppConfig(
        cameras=[CameraConfig(camera_id="cam_e", source="x", label="Evidence cam")],
        schedules=[CameraSchedule(camera_id="cam_e", restricted=True, allowed=[])],
        thresholds=ThresholdConfig(clip_fps=5, clip_pre_s=1, clip_post_s=1, clip_format=clip_format),
    )


def _packet(ts: float, i: int):
    from core.packets import SceneFeatures, TrackBox, TrackPacket
    frame = np.full((240, 320, 3), (i * 7) % 255, np.uint8)
    t = TrackBox(track_id=1, bbox=[20, 20, 90, 200], bbox_norm=[.06, .08, .28, .83], score=0.9,
                 class_id=0, class_label="person", centroid=[55, 110], centroid_norm=[.17, .46],
                 area_px=12600, aspect_ratio=0.39)
    return TrackPacket(camera_id="cam_e", frame_id=i, timestamp=ts, frame=frame,
                       frame_shape=[240, 320, 3], tracks=[t],
                       scene_features=SceneFeatures(track_count=1, person_count=1))


def test_evidence_paths_are_deterministic():
    ts = time.mktime((2026, 10, 15, 12, 0, 0, 0, 0, -1))
    assert ev.evidence_paths("abc", ts, "webm") == (
        "clips/2026-10-15/abc/snapshot.jpg", "clips/2026-10-15/abc/clip.webm")
    assert ev.evidence_paths("abc", ts, "jpeg_seq")[1] == "clips/2026-10-15/abc/frames"


def test_recorder_writes_snapshot_clip_status_and_thumbnail(tmp_path):
    cfg = _cfg()
    alerts, stop = queue.Queue(), threading.Event()

    class Board:
        def get(self, cam):
            return "connected"

    rec = ev.EvidenceRecorder(cfg, alerts, stop, output_dir=str(tmp_path), status_board=Board())
    rec.start()
    t0 = time.time()
    for i in range(10):                         # 1 s of pre-roll at clip_fps
        rec.push(_packet(t0 + i * 0.2 - 1.8, i))
    snap, clip = ev.evidence_paths("a1", t0, "webm")
    alert = _make_alert(t0, snap, clip)
    alerts.put(alert)
    for i in range(10, 16):                     # post-roll frames
        rec.push(_packet(t0 + (i - 10) * 0.2, i))
        time.sleep(0.2)
    deadline = time.time() + 6
    while time.time() < deadline and not (tmp_path / clip).exists():
        time.sleep(0.1)
    stop.set()
    rec.join(timeout=5)

    assert (tmp_path / snap).stat().st_size > 1000
    data = (tmp_path / clip).read_bytes()
    assert b"V_VP8" in data, "clip must be VP8 WebM (browser-playable)"
    status = json.loads((tmp_path / "status" / "cameras.json").read_text())
    cam = status["cameras"][0]
    assert cam["camera_id"] == "cam_e" and cam["status"] == "connected"
    assert cam["person_count"] == 1 and cam["restricted_now"] is True and cam["alerts_session"] == 1
    assert (tmp_path / "status" / "frames" / "cam_e.jpg").stat().st_size > 500


def _make_alert(ts: float, snap: str, clip: str) -> ConfirmedAlert:
    from core.packets import AlertMeta, SceneFeatures, ThresholdVerdict
    v = ThresholdVerdict(window_size=3, frames_in_violation=3, frames_evaluated=3, raw_score=1.0,
                         threshold=0.6, passed=True, cooldown_active=False,
                         camera_restricted=True, schedule_summary="always restricted")
    meta = AlertMeta(bbox=[1, 1, 2, 2], bbox_norm=[0, 0, .1, .1], centroid=[1, 1],
                     centroid_norm=[0, 0], area_px=1, aspect_ratio=1.0, wall_time="12:00:00",
                     hour_of_day=12, day_of_week="Monday", schedule_summary="always restricted",
                     violation_history=[True] * 3, threshold_verdict=v,
                     scene=SceneFeatures(track_count=1, person_count=1), class_label="person",
                     detection_score=0.9, camera_id="cam_e", camera_label="Evidence cam")
    return ConfirmedAlert(alert_id="a1", camera_id="cam_e", timestamp=ts, ts_iso="t",
                          event_type="unauth_access", track_id=1, confidence=1.0, zone_id="cam_e",
                          clip_path=clip, snapshot_path=snap, meta=meta)


def test_deduplicator_reads_generic_per_event_settings_and_plans_paths():
    cfg = ThresholdConfig(violence_min_confidence=0.9, violence_global_cooldown_s=0.0,
                          unauth_min_confidence=0.1, clip_format="webm")
    d = Deduplicator(queue.Queue(), queue.Queue(), threading.Event(), cfg)
    assert d._min_conf("violence") == 0.9
    assert d._min_conf("unauth_access") == 0.1
    assert d._min_conf("unknown_type") == 0.5          # default
    assert d._global_cooldown("violence") == 0.0


def test_jittery_5fps_camera_keeps_its_clip_frames(tmp_path):
    rec = ev.EvidenceRecorder(_cfg(), queue.Queue(), threading.Event(), output_dir=str(tmp_path))
    jitter = [0.0, -0.012, 0.015, -0.02, 0.008, -0.005]
    for i in range(20):                                   # 4 s; some gaps are just under 200 ms
        rec.push(_packet(1000 + i * 0.2 + jitter[i % 6], i))
    assert len(rec._buffers["cam_e"]) >= 19               # the old rule kept about 2/3


def test_25fps_camera_is_still_thinned_to_clip_fps(tmp_path):
    rec = ev.EvidenceRecorder(_cfg(), queue.Queue(), threading.Event(), output_dir=str(tmp_path))
    for i in range(75):                                   # 3 s at 25 fps, clip_fps 5
        rec.push(_packet(1000 + i / 25, i))
    assert 15 <= len(rec._buffers["cam_e"]) <= 17


def test_clip_plays_in_real_time():
    assert abs(ev.playback_fps([0, 0.2, 0.4, 0.6], 5) - 5.0) < 1e-6
    assert abs(ev.playback_fps([0, 0.5, 1.0], 5) - 2.0) < 1e-6      # 2 fps source isn't sped up
    assert ev.playback_fps([7.0], 5) == 5 and ev.playback_fps([7.0, 7.0], 5) == 5
