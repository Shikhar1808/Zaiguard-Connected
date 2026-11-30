"""
e2e_tests/producers.py

Builds REAL upstream alerts using the actual producer code — no hand-written
payloads — so the contract and end-to-end tests exercise exactly what each
module sends to the Alert Engine in production.

    Zaiguard-Prototype   classifier -> Deduplicator -> ConfirmedAlert
                         -> AlertEngineClient._map_to_raw_event()
    dog-threat-detector  detect_threat.send_alert_engine_event()

Must run inside the Zaiguard-Prototype virtualenv (it has loguru, numpy,
pydantic, requests, cv2 and ultralytics, which both producers import).

CLI:  python producers.py            -> prints a JSON list of payloads
"""

from __future__ import annotations

import json
import queue
import sys
import threading
import time
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
PROTO_DIR = ROOT / "Zaiguard-Prototype"
DOG_DIR = ROOT / "dog-threat-detector-main"
for p in (PROTO_DIR, DOG_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np  # noqa: E402

from classifiers.dog_threat import DogThreatClassifier  # noqa: E402
from classifiers.unauth_access import UnauthAccessClassifier  # noqa: E402
from core.config_loader import CameraSchedule, ThresholdConfig  # noqa: E402
from core.packets import ConfirmedAlert, SceneFeatures, TrackBox, TrackPacket  # noqa: E402
from postproc.deduplicator import Deduplicator  # noqa: E402


# ── track / packet builders (same shapes the tracker emits) ──────────────────

def _track(track_id: int, label: str, bbox: list[int], score: float = 0.92) -> TrackBox:
    x1, y1, x2, y2 = bbox
    w, h = max(x2 - x1, 1), max(y2 - y1, 1)
    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
    return TrackBox(
        track_id=track_id,
        bbox=bbox,
        bbox_norm=[x1 / 640, y1 / 480, x2 / 640, y2 / 480],
        score=score,
        class_id=0 if label == "person" else 16,
        class_label=label,
        centroid=[cx, cy],
        centroid_norm=[cx / 640, cy / 480],
        area_px=w * h,
        aspect_ratio=round(w / h, 3),
    )


def _packet(camera_id: str, frame_id: int, tracks: list[TrackBox]) -> TrackPacket:
    return TrackPacket(
        camera_id=camera_id,
        frame_id=frame_id,
        timestamp=time.time(),
        frame=np.zeros((480, 640, 3), dtype=np.uint8),
        frame_shape=[480, 640, 3],
        tracks=tracks,
        scene_features=SceneFeatures(
            track_count=len(tracks),
            person_count=sum(t.class_label == "person" for t in tracks),
        ),
    )


def _thresholds() -> ThresholdConfig:
    return ThresholdConfig(
        unauth_min_frames=3,
        unauth_score=0.6,
        unauth_cooldown_s=0.0,
        unauth_global_cooldown_s=0.0,
        unauth_min_confidence=0.0,
        dog_attack_accel_threshold=10.0,
        dog_attack_min_frames=3,
        dog_attack_global_cooldown_s=0.0,
    )


# ── classifier candidates ────────────────────────────────────────────────────

def unauth_candidates(camera_id: str):
    """Person on an always-restricted camera -> unauth_access candidates."""
    sched = CameraSchedule(camera_id=camera_id, label=f"E2E {camera_id}",
                           restricted=True, allowed=[])
    clf = UnauthAccessClassifier([sched], _thresholds())
    clf.setup()
    out = []
    for f in range(1, 8):
        out.extend(clf.classify(_packet(camera_id, f, [_track(1, "person", [10, 10, 100, 200])])))
        if out:
            break
    return out


def dog_candidates(camera_id: str):
    """Dog lunging into a person -> dog_attack candidates."""
    clf = DogThreatClassifier(_thresholds())
    clf.setup()
    human = _track(2, "person", [200, 200, 280, 350])
    out = []
    for f, box in enumerate([[50, 200, 100, 240], [80, 200, 130, 240],
                             [150, 200, 200, 240], [210, 200, 260, 240],
                             [215, 200, 265, 240]], start=1):
        out.extend(clf.classify(_packet(camera_id, f, [_track(1, "dog", box), human])))
        if out:
            break
    return out


def confirm(candidates) -> list[ConfirmedAlert]:
    """Runs candidates through the real Deduplicator thread."""
    in_q, out_q, stop = queue.Queue(), queue.Queue(), threading.Event()
    dedup = Deduplicator(in_q, out_q, stop, _thresholds(), save_clips=False)
    dedup.start()
    for c in candidates:
        in_q.put(c)
    confirmed = []
    deadline = time.time() + 5
    while len(confirmed) < len(candidates) and time.time() < deadline:
        try:
            confirmed.append(out_q.get(timeout=0.2))
        except queue.Empty:
            pass
    stop.set()
    dedup.join(timeout=2)
    return confirmed


def prototype_alerts(camera_prefix: str = "E2E_CAM") -> list[ConfirmedAlert]:
    alerts = confirm(unauth_candidates(f"{camera_prefix}_UNAUTH"))
    alerts += confirm(dog_candidates(f"{camera_prefix}_DOG"))
    return alerts


# ── dog-threat-detector standalone payload ───────────────────────────────────

def dog_detector_payload(url: str = "http://capture.invalid/events",
                         risk_score: int = 82, conf: float = 0.91) -> dict:
    """Calls the real send_alert_engine_event() and captures what it POSTs."""
    try:
        import detect_threat
    except (ImportError, OSError):
        # send_alert_engine_event() never touches YOLO; only the module-level
        # `from ultralytics import YOLO` needs torch. If torch cannot load on
        # this machine, stub ultralytics so the payload builder can still be
        # checked. (The torch problem itself is reported by the unit stage.)
        import types
        sys.modules.pop("ultralytics", None)
        stub = types.ModuleType("ultralytics")
        stub.YOLO = object
        sys.modules["ultralytics"] = stub
        import detect_threat

    captured: dict = {}

    def fake_post(u, json=None, timeout=None):  # noqa: A002
        captured["url"], captured["json"] = u, json

    def fake_post_serializing(u, json=None, timeout=None):  # noqa: A002
        import json as _json
        _json.dumps(json)          # what requests does — fails on numpy types
        fake_post(u, json=json, timeout=timeout)

    # Real tracking hands the function numpy ints / floats, not Python ones
    with patch.object(detect_threat.requests, "post", side_effect=fake_post_serializing):
        detect_threat.send_alert_engine_event(url, "dog_detector_standalone",
                                              dog_id=np.int32(7), person_id=np.int32(3),
                                              risk_score=risk_score, conf=np.float32(conf))
    assert "json" in captured, "send_alert_engine_event did not POST (payload not serializable?)"
    return captured["json"]


def all_payloads() -> list[dict]:
    from postproc.alert_engine_client import AlertEngineClient
    client = AlertEngineClient(base_url="http://capture.invalid")
    out = [{"source": f"prototype:{a.event_type}", "payload": client._map_to_raw_event(a)}
           for a in prototype_alerts()]
    out.append({"source": "dog-threat-detector:dog_attack", "payload": dog_detector_payload()})
    return out


if __name__ == "__main__":
    from core.logger import log
    log.remove()  # keep stdout clean JSON
    print(json.dumps(all_payloads(), default=str))
