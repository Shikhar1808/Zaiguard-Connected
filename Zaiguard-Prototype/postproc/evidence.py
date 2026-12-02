"""
postproc/evidence.py

Evidence + live camera status, independent of the OpenCV preview window
(so headless deployments still save clips and feed the dashboard).

  * Snapshot + clip per ConfirmedAlert, written to the paths the
    Deduplicator already put on the alert (evidence_paths()), so the alert
    JSON, the alert engine (frame_ref) and the dashboard all agree on where
    the evidence lives — even though the clip is finished a few seconds
    after the alert is dispatched (post-roll).
  * outputs/status/cameras.json     every ~2 s  (status, fps, counts)
  * outputs/status/frames/<cam>.jpg every ~1 s  (annotated thumbnail)

The backbone hands every processed TrackPacket to push().
"""

from __future__ import annotations

import json
import os
import queue
import threading
import time
from collections import defaultdict, deque
from datetime import datetime
from pathlib import Path

import cv2

from core.config_loader import AppConfig
from core.logger import log
from core.packets import ConfirmedAlert, TrackPacket
from postproc.annotate import annotate

_TICK_S = 0.1
_THUMB_EVERY_S = 1.0
_STATUS_EVERY_S = 2.0
_THUMB_WIDTH = 640


def clip_extension(clip_format: str) -> str:
    return {"webm": ".webm", "mp4": ".mp4"}.get(clip_format, "")


def evidence_paths(alert_id: str, timestamp: float, clip_format: str) -> tuple[str, str]:
    """(snapshot, clip) paths relative to the output dir. Deterministic per alert."""
    day = time.strftime("%Y-%m-%d", time.localtime(timestamp))
    base = f"clips/{day}/{alert_id}"
    ext = clip_extension(clip_format)
    clip = f"{base}/clip{ext}" if ext else f"{base}/frames"
    return f"{base}/snapshot.jpg", clip


def playback_fps(timestamps: list[float], default: float) -> float:
    """Frame rate that makes the clip last as long as the event really did."""
    span = timestamps[-1] - timestamps[0] if len(timestamps) > 1 else 0.0
    return min(max((len(timestamps) - 1) / span, 1.0), 30.0) if span > 0 else default


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


class EvidenceRecorder(threading.Thread):
    def __init__(
        self,
        config: AppConfig,
        alert_queue: queue.Queue,
        stop_event: threading.Event,
        output_dir: str = "outputs",
        status_board=None,
    ) -> None:
        super().__init__(name="evidence-recorder", daemon=True)
        th = config.thresholds
        self.alert_queue = alert_queue
        self.stop_event = stop_event
        self.status_board = status_board
        self.out = Path(output_dir)
        self.clip_fps = max(1, int(th.clip_fps))
        self.pre_s, self.post_s = float(th.clip_pre_s), float(th.clip_post_s)
        self.clip_format = th.clip_format
        self.snap_q, self.clip_q = th.snapshot_jpeg_quality, th.clip_jpeg_quality
        self.cameras = {c.camera_id: c for c in config.cameras if c.enabled}
        self.schedules = {s.camera_id: s for s in config.unauth_schedules()}

        n = int(self.clip_fps * (self.pre_s + self.post_s + 2))
        self._lock = threading.Lock()
        self._buffers: dict[str, deque] = defaultdict(lambda: deque(maxlen=n))
        self._next_clip_ts: dict[str, float] = defaultdict(float)
        self._last: dict[str, TrackPacket] = {}
        self._last_at: dict[str, float] = {}
        self._frame_times: dict[str, deque] = defaultdict(lambda: deque(maxlen=30))
        self._alerts_today: dict[str, int] = defaultdict(int)
        self._pending: list[tuple[float, ConfirmedAlert]] = []

    # ── called from the backbone thread ───────────────────────────────────────

    def push(self, packet: TrackPacket) -> None:
        with self._lock:
            cam = packet.camera_id
            self._last[cam] = packet
            self._last_at[cam] = time.time()
            self._frame_times[cam].append(packet.timestamp)
            # Fixed slots, like FrameSampler: with a minimum gap, a frame arriving a
            # few ms early was skipped, so 5 fps cameras kept only 3-4 fps.
            due, interval = self._next_clip_ts[cam], 1.0 / self.clip_fps
            if packet.timestamp >= due:
                self._buffers[cam].append((packet.timestamp, packet))
                self._next_clip_ts[cam] = max(due + interval, packet.timestamp - interval)

    # ── helpers ───────────────────────────────────────────────────────────────

    def restricted_now(self, cam: str) -> bool:
        s = self.schedules.get(cam)
        return bool(s and s.restricted and not s.is_allowed_now(datetime.now().hour, datetime.now().weekday()))

    def _save_snapshot(self, alert: ConfirmedAlert) -> None:
        with self._lock:
            pkt = self._last.get(alert.camera_id)
        if pkt is None or not alert.snapshot_path:
            log.warning("No frame for {} — snapshot skipped", alert.camera_id)
            return
        img = annotate(pkt, self.restricted_now(alert.camera_id),
                       f"{alert.event_type}  {alert.camera_id}  {alert.ts_iso}")
        ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, self.snap_q])
        if ok:
            _atomic_write_bytes(self.out / alert.snapshot_path, enc.tobytes())
            log.info("Snapshot saved: {}", alert.snapshot_path)

    def _save_clip(self, alert: ConfirmedAlert) -> None:
        if not alert.clip_path:
            return
        lo, hi = alert.timestamp - self.pre_s, alert.timestamp + self.post_s
        with self._lock:
            frames = [p for ts, p in self._buffers.get(alert.camera_id, ()) if lo <= ts <= hi]
        if not frames:
            log.warning("No buffered frames for {} — clip skipped", alert.camera_id)
            return
        restricted = self.restricted_now(alert.camera_id)
        target = self.out / alert.clip_path
        target.parent.mkdir(parents=True, exist_ok=True)
        if self.clip_format in ("webm", "mp4"):
            fourcc = "VP80" if self.clip_format == "webm" else "avc1"
            h, w = frames[0].frame.shape[:2]
            fps = playback_fps([p.timestamp for p in frames], self.clip_fps)
            tmp = target.with_name("partial_" + target.name)
            writer = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*fourcc), fps, (w, h))
            if not writer.isOpened() and self.clip_format == "mp4":
                writer = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
            for p in frames:
                writer.write(annotate(p, restricted))
            writer.release()
            os.replace(tmp, target)
        else:
            target.mkdir(parents=True, exist_ok=True)
            for i, p in enumerate(frames):
                cv2.imwrite(str(target / f"{i:04d}.jpg"), annotate(p, restricted),
                            [cv2.IMWRITE_JPEG_QUALITY, self.clip_q])
        log.info("Clip saved: {} ({} frames)", alert.clip_path, len(frames))

    def _write_thumbnails(self) -> None:
        with self._lock:
            latest = dict(self._last)
        for cam, pkt in latest.items():
            img = annotate(pkt, self.restricted_now(cam))
            h, w = img.shape[:2]
            if w > _THUMB_WIDTH:
                img = cv2.resize(img, (_THUMB_WIDTH, int(h * _THUMB_WIDTH / w)), interpolation=cv2.INTER_AREA)
            ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 70])
            if ok:
                _atomic_write_bytes(self.out / "status" / "frames" / f"{cam}.jpg", enc.tobytes())

    def status_snapshot(self) -> dict:
        now = time.time()
        cams = []
        with self._lock:
            for cam_id, cfg in self.cameras.items():
                pkt, last_at = self._last.get(cam_id), self._last_at.get(cam_id)
                times = list(self._frame_times.get(cam_id, ()))
                fps = (len(times) - 1) / (times[-1] - times[0]) if len(times) > 1 and times[-1] > times[0] else 0.0
                state = self.status_board.get(cam_id) if self.status_board else "unknown"
                if state == "connected" and (last_at is None or now - last_at > 8):
                    state = "stalled"
                sched = self.schedules.get(cam_id)
                cams.append({
                    "camera_id": cam_id,
                    "label": cfg.label or cam_id,
                    "status": state,
                    "last_frame_at": last_at,
                    "fps": round(fps, 1),
                    "person_count": sum(t.class_label == "person" for t in pkt.tracks) if pkt else 0,
                    "dog_count": sum(t.class_label == "dog" for t in pkt.tracks) if pkt else 0,
                    "track_count": len(pkt.tracks) if pkt else 0,
                    "restricted_now": self.restricted_now(cam_id),
                    "schedule_summary": sched.schedule_summary if sched else "unrestricted",
                    "alerts_session": self._alerts_today.get(cam_id, 0),
                    "frame_size": list(pkt.frame.shape[:2][::-1]) if pkt else None,
                })
        return {"generated_at": now, "pid": os.getpid(), "cameras": cams}

    def _write_status(self) -> None:
        data = json.dumps(self.status_snapshot(), indent=1).encode()
        _atomic_write_bytes(self.out / "status" / "cameras.json", data)

    # ── thread ────────────────────────────────────────────────────────────────

    def run(self) -> None:
        log.info("EvidenceRecorder started | clip_format={} output={}", self.clip_format, self.out)
        next_thumb = next_status = 0.0
        while not self.stop_event.is_set():
            try:
                alert: ConfirmedAlert = self.alert_queue.get(timeout=_TICK_S)
                self._alerts_today[alert.camera_id] += 1
                try:
                    self._save_snapshot(alert)
                except Exception as exc:
                    log.warning("Snapshot failed: {}", exc)
                self._pending.append((time.time() + self.post_s, alert))
            except queue.Empty:
                pass

            now = time.time()
            due = [a for t, a in self._pending if t <= now]
            self._pending = [(t, a) for t, a in self._pending if t > now]
            for a in due:
                try:
                    self._save_clip(a)
                except Exception as exc:
                    log.warning("Clip failed: {}", exc)

            try:
                if now >= next_thumb:
                    self._write_thumbnails()
                    next_thumb = now + _THUMB_EVERY_S
                if now >= next_status:
                    self._write_status()
                    next_status = now + _STATUS_EVERY_S
            except Exception as exc:
                log.debug("Status write failed: {}", exc)

        for _, a in self._pending:            # flush post-roll on shutdown
            try:
                self._save_clip(a)
            except Exception:
                pass
        log.info("EvidenceRecorder stopped")
