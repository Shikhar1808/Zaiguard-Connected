"""
postproc/deduplicator.py

Two-gate filter + cross-camera deduplication.
Saves the annotated alert snapshot (outputs/clips/YYYY-MM-DD/<id>.jpg) so
snapshot_path is set before any sink sees the alert, preview or not.
Pushes ConfirmedAlerts to TWO queues:
  - confirmed_alerts  →  Alerter (JSONL + JSON writing)
  - preview_alerts    →  PreviewRenderer (flash + clip save)
Both are non-blocking puts; full queues drop silently.
"""

from __future__ import annotations

import queue
import threading
import time
import uuid
from collections import defaultdict

from core.config_loader import ThresholdConfig
from core.logger import log
from core.packets import AlertCandidate, ConfirmedAlert
from postproc.evidence import evidence_paths

# Config key prefix per event type (thresholds.yaml). Any event type not listed
# uses its own name, e.g. violence_min_confidence / violence_global_cooldown_s.
_CONFIG_PREFIX = {"unauth_access": "unauth", "road_accident": "accident"}


class Deduplicator(threading.Thread):
    def __init__(
        self,
        in_queue: queue.Queue,
        out_queue: queue.Queue,          # → Alerter
        stop_event: threading.Event,
        thresholds: ThresholdConfig,
        output_dir: str = "outputs",
        save_clips: bool = True,
        preview_alert_queue: queue.Queue | None = None,  # → PreviewRenderer
        evidence_queue: queue.Queue | None = None,       # → EvidenceRecorder
    ) -> None:
        super().__init__(name="deduplicator", daemon=True)
        self.in_queue            = in_queue
        self.out_queue           = out_queue
        self.preview_alert_queue = preview_alert_queue
        self.evidence_queue      = evidence_queue
        self.stop_event          = stop_event
        self.cfg                 = thresholds
        self.save_clips          = save_clips

        # (event_type, camera_id) → last confirmed timestamp
        self._last_global: dict[tuple, float] = defaultdict(float)

    def _setting(self, event_type: str, name: str, default: float) -> float:
        prefix = _CONFIG_PREFIX.get(event_type, event_type)
        return float(getattr(self.cfg, f"{prefix}_{name}", default))

    def _min_conf(self, event_type: str) -> float:
        return self._setting(event_type, "min_confidence", 0.50)

    def _global_cooldown(self, event_type: str) -> float:
        return self._setting(event_type, "global_cooldown_s", 15.0)

    def _global_key(self, c: AlertCandidate) -> tuple:
        return (c.event_type, c.camera_id)

    def _in_global_cooldown(self, c: AlertCandidate) -> bool:
        elapsed = time.time() - self._last_global[self._global_key(c)]
        return elapsed < self._global_cooldown(c.event_type)

    def _touch(self, c: AlertCandidate) -> None:
        self._last_global[self._global_key(c)] = time.time()

    def run(self) -> None:
        log.info("Deduplicator started")

        while not self.stop_event.is_set():
            try:
                c: AlertCandidate = self.in_queue.get(timeout=0.5)
            except queue.Empty:
                continue

            # Gate 1 — minimum confidence
            if c.confidence < self._min_conf(c.event_type):
                log.debug("Dropped: conf {:.3f} < min {:.3f}",
                          c.confidence, self._min_conf(c.event_type))
                continue

            # Gate 2 — global per-camera cooldown
            if self._in_global_cooldown(c):
                log.debug("Suppressed (cooldown): {} cam={}", c.event_type, c.camera_id)
                continue

            self._touch(c)
            alert_id = str(uuid.uuid4())

            # Evidence paths are fixed now (relative to the output dir) so the
            # JSON record and the alert engine can reference them before the
            # EvidenceRecorder finishes writing the clip (post-roll).
            snapshot_path = clip_path = None
            if self.save_clips:
                snapshot_path, clip_path = evidence_paths(
                    alert_id, c.timestamp, getattr(self.cfg, "clip_format", "webm"))

            confirmed = ConfirmedAlert(
                alert_id=alert_id,
                camera_id=c.camera_id,
                timestamp=c.timestamp,
                ts_iso=time.strftime(
                    "%Y-%m-%dT%H:%M:%S", time.localtime(c.timestamp)
                ),
                event_type=c.event_type,
                track_id=c.track_id,
                confidence=c.confidence,
                zone_id=c.zone_id,
                clip_path=clip_path,          # written by EvidenceRecorder
                snapshot_path=snapshot_path,  # written by EvidenceRecorder
                embeddings=c.embeddings,
                meta=c.meta,
                extra=c.extra,
            )

            log.warning(
                "CONFIRMED | id={}  cam={}  track={}  time={}  conf={:.3f}  severity={}",
                alert_id[:8], confirmed.camera_id,
                confirmed.track_id, confirmed.meta.wall_time,
                confirmed.confidence, confirmed.meta.severity,
            )

            # Push to alerter (JSONL / JSON writing)
            try:
                self.out_queue.put_nowait(confirmed)
            except queue.Full:
                log.debug("confirmed_alerts full — dropped")

            # Push to evidence recorder (snapshot + clip) and preview (flash)
            for q in (self.evidence_queue, self.preview_alert_queue):
                if q is not None:
                    try:
                        q.put_nowait(confirmed)
                    except queue.Full:
                        pass

        log.info("Deduplicator stopped")