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
from pathlib import Path

import cv2

from core.config_loader import ThresholdConfig
from core.logger import log
from core.packets import AlertCandidate, ConfirmedAlert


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
    ) -> None:
        super().__init__(name="deduplicator", daemon=True)
        self.in_queue            = in_queue
        self.out_queue           = out_queue
        self.preview_alert_queue = preview_alert_queue
        self.stop_event          = stop_event
        self.cfg                 = thresholds
        self.save_clips          = save_clips
        self._clip_dir           = Path(output_dir) / "clips"

        # (event_type, camera_id) → last confirmed timestamp
        self._last_global: dict[tuple, float] = defaultdict(float)

    # event_type → ThresholdConfig field prefix
    _PREFIX = {"unauth_access": "unauth", "road_accident": "accident", "dog_attack": "dog_attack", "violence": "violence"}

    def _min_conf(self, event_type: str) -> float:
        return getattr(self.cfg, f"{self._PREFIX.get(event_type, 'unauth')}_min_confidence")

    def _global_cooldown(self, event_type: str) -> float:
        return getattr(self.cfg, f"{self._PREFIX.get(event_type, 'unauth')}_global_cooldown_s")

    def _global_key(self, c: AlertCandidate) -> tuple:
        return (c.event_type, c.camera_id)

    def _in_global_cooldown(self, c: AlertCandidate) -> bool:
        elapsed = time.time() - self._last_global[self._global_key(c)]
        return elapsed < self._global_cooldown(c.event_type)

    def _touch(self, c: AlertCandidate) -> None:
        self._last_global[self._global_key(c)] = time.time()

    def _save_snapshot(self, c: AlertCandidate, alert_id: str) -> str | None:
        frame = c._frame
        if frame is None:
            return None
        try:
            img = frame.copy()
            x1, y1, x2, y2 = c.meta.bbox
            cv2.rectangle(img, (x1, y1), (max(x1, x2 - 1), max(y1, y2 - 1)), (30, 30, 220), 2)
            cv2.putText(img, f"{c.event_type} {c.confidence:.2f} {c.meta.wall_time}",
                        (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (30, 30, 220), 2, cv2.LINE_AA)
            day_dir = self._clip_dir / time.strftime("%Y-%m-%d", time.localtime(c.timestamp))
            day_dir.mkdir(parents=True, exist_ok=True)   # date folder → StorageCleanup removes it
            path = day_dir / f"{alert_id[:8]}.jpg"
            cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, self.cfg.snapshot_jpeg_quality])
            return str(path)
        except Exception as exc:
            log.warning("Snapshot save failed: {}", exc)
            return None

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
                clip_path=None,       # clips are written later by PreviewRenderer
                snapshot_path=self._save_snapshot(c, alert_id) if self.save_clips else None,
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

            # Push to preview renderer (flash + clip save)
            if self.preview_alert_queue is not None:
                try:
                    self.preview_alert_queue.put_nowait(confirmed)
                except queue.Full:
                    pass

        log.info("Deduplicator stopped")