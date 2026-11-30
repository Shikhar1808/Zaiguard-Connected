"""
classifiers/road_accident.py

Frame-level road accident classifier (crash_type_model.onnx).

Model contract
--------------
  input  "clip"   float32 [batch, 32, 3, 224, 224]  RGB, ImageNet-normalised
  output "logits" float32 [batch, 5]                class index → accident_class_labels

The model sees the whole frame (no per-track crops), so every alert is
camera-level: track_id = -1, bbox = full frame. Vehicle track IDs visible
at the moment of firing go into extra["involved_ids"].

Threshold engine (per camera)
-----------------------------
  Step 1  Buffer   — keep the last `accident_clip_len` frames (224×224 uint8)
  Step 2  Infer    — every `accident_stride` frames once the buffer is full
  Step 3  Score    — crash_prob = 1 − softmax[accident_negative_class]
  Step 4  Window   — deque of the last `accident_window` hit/miss results
  Step 5  Fire     — hits >= accident_min_hits AND not in cooldown
"""

from __future__ import annotations

import time
from collections import defaultdict, deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from classifiers.base_classifier import BaseClassifier
from core.config_loader import ThresholdConfig
from core.logger import log
from core.packets import (
    SCHEMA_VERSION,
    AlertCandidate,
    AlertEmbeddings,
    AlertMeta,
    ThresholdVerdict,
    TrackPacket,
)

_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)
_SIZE = 224
VEHICLE_CLASSES = {"car", "truck", "bus", "motorcycle", "bicycle"}


def preprocess_clip(frames: list[np.ndarray]) -> np.ndarray:
    """list of 224×224 RGB uint8 → [1, T, 3, 224, 224] float32, ImageNet-normalised."""
    x = np.stack(frames).astype(np.float32).transpose(0, 3, 1, 2) / 255.0
    return ((x - _MEAN) / _STD)[None].astype(np.float32)


def softmax(z: np.ndarray) -> np.ndarray:
    e = np.exp(z - z.max())
    return e / e.sum()


class RoadAccidentClassifier(BaseClassifier):
    event_type = "road_accident"

    def __init__(
        self,
        thresholds: ThresholdConfig,
        model_path: str,
        camera_labels: dict[str, str] | None = None,
        cameras: list[str] | None = None,
    ) -> None:
        super().__init__()
        self.cfg = thresholds
        self.model_path = model_path
        self.camera_labels = camera_labels or {}
        self.cameras = set(cameras or [])          # empty = every camera
        self._session = None
        self._input_name = "clip"
        self._frames: dict[str, deque] = defaultdict(
            lambda: deque(maxlen=self.cfg.accident_clip_len)
        )
        self._since_infer: dict[str, int] = defaultdict(int)
        self._hits: dict[str, deque] = defaultdict(
            lambda: deque(maxlen=self.cfg.accident_window)
        )
        self._last_alert: dict[str, float] = {}

    # ── lifecycle ─────────────────────────────────────────────────────────────

    def setup(self) -> None:
        if Path(self.model_path).exists():
            from inference.backbone import _build_session   # GPU→CPU fallback, never raises
            self._session = _build_session(self.model_path)
        if self._session is None:
            log.warning("RoadAccidentClassifier disabled — no model at '{}'", self.model_path)
        else:
            self._input_name = self._session.get_inputs()[0].name
            log.info(
                "RoadAccidentClassifier ready | clip={} stride={} score={:.2f} hits={}/{} labels={}",
                self.cfg.accident_clip_len, self.cfg.accident_stride, self.cfg.accident_score,
                self.cfg.accident_min_hits, self.cfg.accident_window, self.cfg.accident_class_labels,
            )
        self.ready.set()

    def teardown(self) -> None:
        self._session = None

    # ── inference ─────────────────────────────────────────────────────────────

    def _infer(self, cam_id: str) -> np.ndarray:
        clip = preprocess_clip(list(self._frames[cam_id]))
        logits = self._session.run(None, {self._input_name: clip})[0][0]
        return softmax(logits)

    def _label(self, idx: int) -> str:
        labels = self.cfg.accident_class_labels
        return labels[idx] if idx < len(labels) else f"class_{idx}"

    # ── main classify ─────────────────────────────────────────────────────────

    def classify(self, packet: TrackPacket) -> list[AlertCandidate]:
        cam_id = packet.camera_id
        if self._session is None or (self.cameras and cam_id not in self.cameras):
            return []

        rgb = cv2.cvtColor(cv2.resize(packet.frame, (_SIZE, _SIZE)), cv2.COLOR_BGR2RGB)
        self._frames[cam_id].append(rgb)
        self._since_infer[cam_id] += 1

        if (len(self._frames[cam_id]) < self.cfg.accident_clip_len
                or self._since_infer[cam_id] < self.cfg.accident_stride):
            return []
        self._since_infer[cam_id] = 0

        probs = self._infer(cam_id)
        neg = self.cfg.accident_negative_class
        crash_prob = float(1.0 - probs[neg])
        crash_idx = int(max((i for i in range(len(probs)) if i != neg), key=lambda i: probs[i]))
        hit = crash_prob >= self.cfg.accident_score
        window = self._hits[cam_id]
        window.append(hit)
        n_hits = int(sum(window))

        log.debug("[{}] accident p={:.3f} type={} hits={}/{}",
                  cam_id, crash_prob, self._label(crash_idx), n_hits, len(window))

        last = self._last_alert.get(cam_id)
        cooldown = last is not None and (time.time() - last) < self.cfg.accident_cooldown_s
        passed = hit and n_hits >= self.cfg.accident_min_hits
        if not passed or cooldown:
            return []
        self._last_alert[cam_id] = time.time()
        return [self._build_alert(packet, crash_prob, crash_idx, probs, list(window), n_hits)]

    # ── alert construction ────────────────────────────────────────────────────

    def _build_alert(self, packet, crash_prob, crash_idx, probs, history, n_hits) -> AlertCandidate:
        cam_id = packet.camera_id
        now = datetime.now()
        H = packet.frame_shape[0] if packet.frame_shape else 0
        W = packet.frame_shape[1] if len(packet.frame_shape) > 1 else 0
        crash_type = self._label(crash_idx)
        severity = "critical" if crash_prob >= 0.90 else "high" if crash_prob >= 0.75 else "medium"
        vehicles = [t.track_id for t in packet.tracks if t.class_label in VEHICLE_CLASSES]

        verdict = ThresholdVerdict(
            window_size=self.cfg.accident_window,
            frames_in_violation=n_hits,
            frames_evaluated=len(history),
            raw_score=round(crash_prob, 4),
            threshold=self.cfg.accident_score,
            passed=True,
            cooldown_active=False,
            camera_restricted=False,
            schedule_summary="n/a",
        )
        meta = AlertMeta(
            bbox=[0, 0, W, H],
            bbox_norm=[0.0, 0.0, 1.0, 1.0],
            centroid=[W // 2, H // 2],
            centroid_norm=[0.5, 0.5],
            area_px=W * H,
            aspect_ratio=round(W / H, 3) if H else 0.0,
            wall_time=now.strftime("%H:%M:%S"),
            hour_of_day=now.hour,
            day_of_week=now.strftime("%A"),
            schedule_summary="n/a",
            violation_history=history,
            threshold_verdict=verdict,
            scene=packet.scene_features,
            class_label=crash_type,
            detection_score=round(crash_prob, 4),
            camera_id=cam_id,
            camera_label=self.camera_labels.get(cam_id) or cam_id,
            frame_width=W,
            frame_height=H,
            track_duration_s=round(self.cfg.accident_clip_len / max(self.cfg.motion_sample_fps, 1), 3),
            track_first_seen_frame=packet.frame_id,
            severity=severity,
        )
        alert = AlertCandidate(
            schema_version=SCHEMA_VERSION,
            camera_id=cam_id,
            frame_id=packet.frame_id,
            timestamp=packet.timestamp,
            event_type=self.event_type,
            track_id=-1,
            confidence=round(crash_prob, 4),
            zone_id=cam_id,
            embeddings=AlertEmbeddings(),
            meta=meta,
            extra={
                "crash_type": crash_type,
                "class_probs": {self._label(i): round(float(p), 4) for i, p in enumerate(probs)},
                "involved_ids": vehicles,
            },
        )
        object.__setattr__(alert, "_frame", packet.frame)
        log.warning("ALERT road_accident | cam={} type={} conf={:.3f} [{}/{}] severity={}",
                    cam_id, crash_type, crash_prob, n_hits, len(history), severity)
        return alert
