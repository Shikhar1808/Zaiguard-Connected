"""
classifiers/road_accident.py

Road accident = crash TRIGGER from vehicle tracks + crash TYPE from a model.

crash_type_model.onnx has no "no crash" class (labels: sideswipe, rear_end,
single, head_on, t_bone), so it cannot decide whether a crash happened. The
trigger does that; the model only names the type afterwards.

Trigger (per camera, every frame, cheap)
----------------------------------------
  1. Per vehicle track: recent (time, centre, size) samples.
  2. Speed is measured in box sizes per second, so it works at any distance.
     decel = 1 − speed_now / speed_before   (0 when the vehicle was not moving)
  3. A frame is a hit when two vehicle boxes overlap (IoU ≥ accident_min_iou)
     and one of them braked hard: score = max decel of the pair ≥ accident_score.
  4. Fire when ≥ accident_min_hits of the last accident_window frames are hits,
     outside the per-camera cooldown.

Type (worker thread, only after a trigger)
------------------------------------------
  input  "clip"   float32 [1, 32, 3, 224, 224]  RGB, ImageNet-normalised
  output "logits" float32 [1, 5]                → accident_class_labels
The last `accident_clip_len` frames are kept per camera. Without the model
file the alert still fires with crash_type "unknown".

shortcut: pair-only trigger — a single vehicle hitting a wall/pole (type
"single") is missed; upgrade: sudden stop of one fast track near the frame
edge or a binary crash/no-crash model.
"""

from __future__ import annotations

import queue
import threading
import time
from collections import defaultdict, deque
from datetime import datetime
from itertools import combinations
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


def _speed(a: tuple, b: tuple) -> float:
    """Box sizes per second between two (t, cx, cy, size, ...) samples."""
    dt = b[0] - a[0]
    if dt <= 0:
        return 0.0
    return float(np.hypot(b[1] - a[1], b[2] - a[2])) / max((a[3] + b[3]) / 2, 1.0) / dt


def deceleration(samples: deque, min_speed: float) -> float:
    """0..1: how much the track slowed down between the older and newer half.
    Speeds are medians of per-step speeds, so one jittery box can't fake a stop."""
    if len(samples) < 8:
        return 0.0
    s = list(samples)
    mid = len(s) // 2
    before = float(np.median([_speed(s[i], s[i + 1]) for i in range(mid)]))
    if before < min_speed:
        return 0.0
    now = float(np.median([_speed(s[i], s[i + 1]) for i in range(len(s) - 5, len(s) - 1)]))
    return float(np.clip(1.0 - now / before, 0.0, 1.0))


class RoadAccidentClassifier(BaseClassifier):
    event_type = "road_accident"

    def __init__(
        self,
        thresholds: ThresholdConfig,
        model_path: str,
        camera_labels: dict[str, str] | None = None,
    ) -> None:
        super().__init__()
        self.cfg = thresholds
        self.model_path = model_path
        self.camera_labels = camera_labels or {}
        self._session = None
        self._input_name = "clip"
        self._frames: dict[str, deque] = defaultdict(lambda: deque(maxlen=self.cfg.accident_clip_len))
        self._tracks: dict[tuple[str, int], deque] = defaultdict(
            lambda: deque(maxlen=self.cfg.accident_track_len))
        self._hits: dict[str, deque] = defaultdict(lambda: deque(maxlen=self.cfg.accident_window))
        self._last_alert: dict[str, float] = {}
        self._inbox: queue.Queue = queue.Queue(maxsize=4)
        self._outbox: queue.Queue = queue.Queue()
        self._worker: threading.Thread | None = None

    # ── lifecycle ─────────────────────────────────────────────────────────────

    def setup(self) -> None:
        if Path(self.model_path).exists():
            from inference.backbone import _build_session   # GPU→CPU fallback, never raises
            self._session = _build_session(self.model_path, self.cfg)
        if self._session is None:
            log.warning("RoadAccident: no type model at '{}' — alerts will say crash_type=unknown",
                        self.model_path)
        else:
            self._input_name = self._session.get_inputs()[0].name
        # Typing runs off the classifier thread (~240 ms CPU) so other classifiers never wait.
        self._worker = threading.Thread(target=self._run, name="AccidentWorker", daemon=True)
        self._worker.start()
        log.info("RoadAccidentClassifier ready | iou>={} decel>={:.2f} hits={}/{} labels={}",
                 self.cfg.accident_min_iou, self.cfg.accident_score, self.cfg.accident_min_hits,
                 self.cfg.accident_window, self.cfg.accident_class_labels)
        self.ready.set()

    def teardown(self) -> None:
        self._stop.set()
        if self._worker:
            self._worker.join(timeout=2)

    def prune_stale_tracks(self, active_ids: set[int], camera_id: str) -> None:
        for key in [k for k in self._tracks if k[0] == camera_id and k[1] not in active_ids]:
            del self._tracks[key]

    # ── pipeline thread ───────────────────────────────────────────────────────

    def classify(self, packet: TrackPacket) -> list[AlertCandidate]:
        job = self.trigger(packet)
        if job is not None:
            try:
                self._inbox.put_nowait(job)
            except queue.Full:
                log.warning("RoadAccident: typing worker busy — trigger on {} dropped", packet.camera_id)
        out = []
        while not self._outbox.empty():
            out.append(self._outbox.get_nowait())
        return out

    def trigger(self, packet: TrackPacket) -> dict | None:
        """Update buffers; return a job when a crash is detected on this frame."""
        cam = packet.camera_id
        self._frames[cam].append(cv2.cvtColor(cv2.resize(packet.frame, (_SIZE, _SIZE)), cv2.COLOR_BGR2RGB))

        H, W = packet.frame.shape[:2]
        # Boxes cut by the frame edge change size as the vehicle enters/leaves,
        # which fakes speed changes — leave them out.
        vehicles = [t for t in packet.tracks if t.class_label in VEHICLE_CLASSES
                    and t.bbox[0] > 2 and t.bbox[1] > 2 and t.bbox[2] < W - 3 and t.bbox[3] < H - 3]
        decel: dict[int, float] = {}
        for t in vehicles:
            samples = self._tracks[(cam, t.track_id)]
            samples.append((packet.timestamp, t.centroid[0], t.centroid[1], float(np.sqrt(t.area_px)), t.bbox))
            decel[t.track_id] = deceleration(samples, self.cfg.accident_min_speed)

        best, pair = 0.0, None
        for a, b in combinations(vehicles, 2):
            # NEW contact only: vehicles already touching on screen a moment ago
            # (dense traffic, perspective overlap) are not a crash.
            if self.iou(a.bbox, b.bbox) >= self.cfg.accident_min_iou and not self._touched_before(cam, a, b):
                score = max(decel[a.track_id], decel[b.track_id])
                if score > best:
                    best, pair = score, (a, b)

        hits = self._hits[cam]
        hits.append(best >= self.cfg.accident_score)
        n_hits = int(sum(hits))
        last = self._last_alert.get(cam)
        if (pair is None or not hits[-1] or n_hits < self.cfg.accident_min_hits
                or len(self._frames[cam]) < self.cfg.accident_clip_len    # type model needs a full clip
                or (last is not None and time.time() - last < self.cfg.accident_cooldown_s)):
            return None
        self._last_alert[cam] = time.time()
        return {"packet": packet, "frames": list(self._frames[cam]), "score": best,
                "pair": pair, "history": list(hits), "n_hits": n_hits}

    def _touched_before(self, cam: str, a, b) -> bool:
        """Were the two boxes already overlapping at the start of their history?"""
        sa, sb = self._tracks[(cam, a.track_id)], self._tracks[(cam, b.track_id)]
        n = min(len(sa), len(sb))
        if n < 8:
            return True                       # too little history to call it new contact
        return self.iou(sa[-n][4], sb[-n][4]) >= self.cfg.accident_min_iou

    # ── worker ────────────────────────────────────────────────────────────────

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                job = self._inbox.get(timeout=0.5)
            except queue.Empty:
                continue
            try:
                self._outbox.put(self.label(job))
            except Exception as exc:
                log.exception("RoadAccident typing failed: {}", exc)

    def label(self, job: dict) -> AlertCandidate:
        probs = None
        if self._session is not None and len(job["frames"]) == self.cfg.accident_clip_len:
            logits = self._session.run(None, {self._input_name: preprocess_clip(job["frames"])})[0][0]
            probs = softmax(logits)
        return self._build_alert(job, probs)

    def _label(self, idx: int) -> str:
        labels = self.cfg.accident_class_labels
        return labels[idx] if idx < len(labels) else f"class_{idx}"

    # ── alert construction ────────────────────────────────────────────────────

    def _build_alert(self, job: dict, probs: np.ndarray | None) -> AlertCandidate:
        packet: TrackPacket = job["packet"]
        a, b = job["pair"]
        conf, history, n_hits = job["score"], job["history"], job["n_hits"]
        cam_id = packet.camera_id
        now = datetime.now()
        H, W = packet.frame.shape[:2]
        crash_type = self._label(int(np.argmax(probs))) if probs is not None else "unknown"
        severity = "critical" if conf >= 0.90 else "high" if conf >= 0.75 else "medium"
        bbox = [min(a.bbox[0], b.bbox[0]), min(a.bbox[1], b.bbox[1]),
                max(a.bbox[2], b.bbox[2]), max(a.bbox[3], b.bbox[3])]
        bw, bh = max(bbox[2] - bbox[0], 1), max(bbox[3] - bbox[1], 1)
        cx, cy = (bbox[0] + bbox[2]) // 2, (bbox[1] + bbox[3]) // 2

        verdict = ThresholdVerdict(
            window_size=self.cfg.accident_window,
            frames_in_violation=n_hits,
            frames_evaluated=len(history),
            raw_score=round(conf, 4),
            threshold=self.cfg.accident_score,
            passed=True,
            cooldown_active=False,
            camera_restricted=False,
            schedule_summary="n/a",
        )
        meta = AlertMeta(
            bbox=bbox,
            bbox_norm=[round(bbox[0] / W, 4), round(bbox[1] / H, 4), round(bbox[2] / W, 4), round(bbox[3] / H, 4)],
            centroid=[cx, cy],
            centroid_norm=[round(cx / W, 4), round(cy / H, 4)],
            area_px=bw * bh,
            aspect_ratio=round(bw / bh, 3),
            wall_time=now.strftime("%H:%M:%S"),
            hour_of_day=now.hour,
            day_of_week=now.strftime("%A"),
            schedule_summary="n/a",
            violation_history=history,
            threshold_verdict=verdict,
            scene=packet.scene_features,
            class_label=crash_type,
            detection_score=round(conf, 4),
            camera_id=cam_id,
            camera_label=self.camera_labels.get(cam_id) or cam_id,
            frame_width=W,
            frame_height=H,
            track_first_seen_frame=packet.frame_id,
            severity=severity,
        )
        extra = {"crash_type": crash_type, "involved_ids": [a.track_id, b.track_id]}
        if probs is not None:
            extra["class_probs"] = {self._label(i): round(float(p), 4) for i, p in enumerate(probs)}
        alert = AlertCandidate(
            schema_version=SCHEMA_VERSION,
            camera_id=cam_id,
            frame_id=packet.frame_id,
            timestamp=packet.timestamp,
            event_type=self.event_type,
            track_id=-1,
            confidence=round(conf, 4),
            zone_id=cam_id,
            embeddings=AlertEmbeddings(),
            meta=meta,
            extra=extra,
        )
        object.__setattr__(alert, "_frame", packet.frame)
        log.warning("ALERT road_accident | cam={} type={} conf={:.3f} vehicles={} [{}/{}] severity={}",
                    cam_id, crash_type, conf, extra["involved_ids"], n_hits, len(history), severity)
        return alert
