"""
classifiers/windowed.py

Shared plumbing for NEW event classifiers (violence, road_accident, …).

A new classifier only has to decide, per frame, which tracks look like its
event. Everything else — sliding-window confirmation, per-track cooldown,
config lookup, embeddings and the AlertCandidate the rest of the pipeline
expects — is done here, identically for every event type.

    class ViolenceClassifier(WindowedClassifier):
        event_type = "violence"

        def evaluate(self, packet):
            return [Observation(track=t, in_violation=..., confidence=...)
                    for t in packet.tracks if t.class_label == "person"]

Config (thresholds.yaml → thresholds:) is read by prefix, no code changes:
    violence_min_frames: 5      sliding-window length
    violence_score: 0.6         fraction of window frames that must violate
    violence_cooldown_s: 30     per-track cooldown
    violence_min_confidence     (used by the deduplicator)
    violence_global_cooldown_s  (used by the deduplicator)
"""

from __future__ import annotations

import math
import time
from abc import abstractmethod
from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from classifiers.base_classifier import BaseClassifier
from core.config_loader import ThresholdConfig
from core.logger import log
from core.packets import (
    AlertCandidate,
    AlertEmbeddings,
    AlertMeta,
    ThresholdVerdict,
    TrackBox,
    TrackPacket,
)


@dataclass
class Observation:
    """One track's verdict for one frame, returned by evaluate()."""
    track: TrackBox
    in_violation: bool
    confidence: float = 0.0                 # 0–1, used when the alert fires
    severity: str | None = None             # low | medium | high | critical
    extra: dict[str, Any] = field(default_factory=dict)


class WindowedClassifier(BaseClassifier):
    """Sliding-window + cooldown classifier base. Implement evaluate()."""

    event_type: str = "base"
    description: str = ""                   # shown in alert metadata

    def __init__(self, thresholds: ThresholdConfig) -> None:
        super().__init__()
        self.cfg = thresholds
        p = self.event_type
        self.window_size = int(self.setting("min_frames", 5))
        self.score_threshold = float(self.setting("score", 0.60))
        self.cooldown_s = float(self.setting("cooldown_s", 30.0))
        self._window: dict[tuple[str, int], deque[bool]] = defaultdict(
            lambda: deque(maxlen=self.window_size)
        )
        self._last_alert: dict[tuple[str, int], float] = {}
        log.debug("{} settings | window={} score={} cooldown={}s",
                  p, self.window_size, self.score_threshold, self.cooldown_s)

    def setting(self, name: str, default: Any) -> Any:
        """Read `<event_type>_<name>` from thresholds.yaml, else default."""
        return getattr(self.cfg, f"{self.event_type}_{name}", default)

    # ── to implement ──────────────────────────────────────────────────────────

    @abstractmethod
    def evaluate(self, packet: TrackPacket) -> list[Observation]:
        """Return one Observation per track worth judging in this frame."""

    # ── shared machinery ──────────────────────────────────────────────────────

    def _verdict(self, key: tuple[str, int], in_violation: bool) -> ThresholdVerdict:
        win = self._window[key]
        win.append(in_violation)
        viols = sum(win)
        total = len(win)
        score = viols / max(total, 1)
        last = self._last_alert.get(key)
        cooldown = last is not None and (time.time() - last) < self.cooldown_s
        return ThresholdVerdict(
            window_size=self.window_size,
            frames_in_violation=viols,
            frames_evaluated=total,
            raw_score=round(score, 3),
            threshold=self.score_threshold,
            passed=total >= self.window_size and score >= self.score_threshold and not cooldown,
            cooldown_active=cooldown,
            camera_restricted=True,
            schedule_summary=self.description or self.event_type,
        )

    def classify(self, packet: TrackPacket) -> list[AlertCandidate]:
        out: list[AlertCandidate] = []
        for obs in self.evaluate(packet):
            key = (packet.camera_id, obs.track.track_id)
            verdict = self._verdict(key, obs.in_violation)
            if not verdict.passed:
                continue
            self._last_alert[key] = time.time()
            out.append(self._build_candidate(packet, obs, verdict))
            log.warning("ALERT {} | cam={} track={} conf={:.3f}",
                        self.event_type, packet.camera_id, obs.track.track_id, obs.confidence)
        return out

    def _build_candidate(self, packet: TrackPacket, obs: Observation,
                         verdict: ThresholdVerdict) -> AlertCandidate:
        now = datetime.now()
        t = obs.track
        x1, y1, x2, y2 = t.bbox_norm
        w, h = round(x2 - x1, 4), round(y2 - y1, 4)
        h_rad = 2 * math.pi * now.hour / 24.0
        d_rad = 2 * math.pi * now.weekday() / 7.0
        conf = round(min(1.0, max(0.0, obs.confidence)), 3)
        severity = obs.severity or ("critical" if conf >= 0.9 else "high" if conf >= 0.75 else "medium")
        frame_h, frame_w = (packet.frame_shape + [0, 0])[:2]
        meta = AlertMeta(
            bbox=t.bbox, bbox_norm=t.bbox_norm, centroid=t.centroid,
            centroid_norm=t.centroid_norm, area_px=t.area_px, aspect_ratio=t.aspect_ratio,
            wall_time=now.strftime("%H:%M:%S"), hour_of_day=now.hour,
            day_of_week=now.strftime("%A"), schedule_summary=verdict.schedule_summary,
            violation_history=list(self._window[(packet.camera_id, t.track_id)]),
            threshold_verdict=verdict, scene=packet.scene_features,
            class_label=t.class_label, detection_score=t.score,
            camera_id=packet.camera_id, camera_label=packet.camera_id,
            frame_width=frame_w, frame_height=frame_h,
            track_first_seen_frame=packet.frame_id, severity=severity,
        )
        return AlertCandidate(
            camera_id=packet.camera_id, frame_id=packet.frame_id,
            timestamp=packet.timestamp, event_type=self.event_type,
            track_id=t.track_id, confidence=conf, zone_id=packet.camera_id,
            embeddings=AlertEmbeddings(
                spatial_embedding=[*t.centroid_norm, w, h, round(w * h, 6), t.aspect_ratio],
                temporal_embedding=[round(math.sin(h_rad), 6), round(math.cos(h_rad), 6),
                                    round(math.sin(d_rad), 6), round(math.cos(d_rad), 6)],
            ),
            meta=meta, extra=obs.extra,
        )
