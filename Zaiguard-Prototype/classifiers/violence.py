"""
classifiers/violence.py

Violence classifier — port of https://github.com/aasthac26/violence-detection.

Models
------
  pose  yolo11s-pose.onnx                 images [1,3,S,S] → output0 [1,56,N]
                                          (cx,cy,w,h, person score, 17 × (x,y,conf))
  GRU   violence_gru_combined_best.onnx   features [1,32,10] → logits [1]  (sigmoid = P(violence))
  stats feature_mean/std_combined.npy     per-feature z-score used in training

Per camera, per frame
---------------------
  1. Pose      — only if the backbone sees a person (an empty frame gives the
                 all-zero feature vector the repo produces anyway)
  2. IDs       — each pose skeleton takes the backbone person track it overlaps
                 most (IoU ≥ 0.3); unmatched skeletons are dropped, as the repo
                 drops persons without a tracker ID
  3. Features  — violence_features.extract_frame_features (verbatim port)
  4. Window    — last 32 vectors → z-score → GRU → sigmoid
  5. Fire      — longest run of (p > violence_score) in the last
                 violence_history windows ≥ violence_min_consecutive, then a
                 per-camera cooldown

Pose costs ~50–100 ms on CPU, so all of the above runs in a worker thread:
classify() only queues the packet and returns alerts the worker finished.
"""

from __future__ import annotations

import queue
import threading
import time
from collections import defaultdict, deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from classifiers.base_classifier import BaseClassifier
from classifiers.violence_features import extract_frame_features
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

_MATCH_IOU = 0.3
_POSE_NMS_IOU = 0.7      # ultralytics default


def letterbox(frame: np.ndarray, size: int) -> tuple[np.ndarray, float, int, int]:
    """BGR frame → [1,3,size,size] RGB float blob, aspect kept, grey padding (ultralytics style)."""
    h, w = frame.shape[:2]
    r = min(size / h, size / w)
    nh, nw = round(h * r), round(w * r)
    top, left = (size - nh) // 2, (size - nw) // 2
    canvas = np.full((size, size, 3), 114, np.uint8)
    canvas[top:top + nh, left:left + nw] = cv2.resize(frame, (nw, nh))
    blob = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32).transpose(2, 0, 1)[None] / 255.0
    return blob, r, left, top


def decode_pose(raw: np.ndarray, r: float, left: int, top: int, conf: float) -> list[tuple[list[int], np.ndarray]]:
    """[1,56,N] → [(bbox xyxy in frame px, keypoints [17,3] in frame px)] after NMS."""
    p = raw[0].T
    p = p[p[:, 4] >= conf]
    if not len(p):
        return []
    x1 = (p[:, 0] - p[:, 2] / 2 - left) / r
    y1 = (p[:, 1] - p[:, 3] / 2 - top) / r
    w, h = p[:, 2] / r, p[:, 3] / r
    keep = cv2.dnn.NMSBoxes(np.column_stack([x1, y1, w, h]).tolist(), p[:, 4].tolist(), conf, _POSE_NMS_IOU)
    out = []
    for i in np.array(keep).flatten():
        kp = p[i, 5:].reshape(17, 3).copy()
        kp[:, 0] = (kp[:, 0] - left) / r
        kp[:, 1] = (kp[:, 1] - top) / r
        out.append(([int(x1[i]), int(y1[i]), int(x1[i] + w[i]), int(y1[i] + h[i])], kp))
    return out


def longest_run(history) -> int:
    run = best = 0
    for hit in history:
        run = run + 1 if hit else 0
        best = max(best, run)
    return best


class ViolenceClassifier(BaseClassifier):
    event_type = "violence"

    def __init__(
        self,
        thresholds: ThresholdConfig,
        model_path: str,
        pose_model_path: str,
        mean_path: str,
        std_path: str,
        camera_labels: dict[str, str] | None = None,
    ) -> None:
        super().__init__()
        self.cfg = thresholds
        self.paths = (model_path, pose_model_path, mean_path, std_path)
        self.camera_labels = camera_labels or {}
        self._gru = self._pose = None
        self._mean = self._std = None
        self._prev: dict[str, dict] = defaultdict(dict)                       # cam → repo prev_states
        self._window: dict[str, deque] = defaultdict(lambda: deque(maxlen=32))
        self._hist: dict[str, deque] = defaultdict(lambda: deque(maxlen=self.cfg.violence_history))
        self._last_alert: dict[str, float] = {}
        # shortcut: one FIFO, drop-oldest when pose can't keep up — dropped frames make
        # per-frame velocities larger than in training; upgrade: GPU or smaller violence_pose_size
        self._inbox: queue.Queue = queue.Queue(maxsize=8)
        self._outbox: queue.Queue = queue.Queue()
        self._dropped = 0
        self._worker: threading.Thread | None = None

    # ── lifecycle ─────────────────────────────────────────────────────────────

    def setup(self) -> None:
        model, pose, mean, std = self.paths
        missing = [p for p in self.paths if not Path(p).exists()]
        if missing:
            log.warning("ViolenceClassifier disabled — missing {}", missing)
        else:
            from inference.backbone import _build_session   # GPU→CPU fallback, never raises
            self._gru, self._pose = _build_session(model, self.cfg), _build_session(pose, self.cfg)
            self._mean = np.load(mean, allow_pickle=False).astype(np.float32)
            self._std = np.load(std, allow_pickle=False).astype(np.float32)
            if self._gru is None or self._pose is None:
                self._gru = self._pose = None
                log.warning("ViolenceClassifier disabled — could not load models")
        if self._gru is not None:
            self._worker = threading.Thread(target=self._run, name="ViolenceWorker", daemon=True)
            self._worker.start()
            log.info("ViolenceClassifier ready | pose={}px p>{:.2f} run {}/{}",
                     self.cfg.violence_pose_size, self.cfg.violence_score,
                     self.cfg.violence_min_consecutive, self.cfg.violence_history)
        self.ready.set()

    def teardown(self) -> None:
        self._stop.set()
        if self._worker:
            self._worker.join(timeout=2)

    # ── pipeline thread: never blocks ─────────────────────────────────────────

    def classify(self, packet: TrackPacket) -> list[AlertCandidate]:
        if self._gru is None:
            return []
        try:
            self._inbox.put_nowait(packet)
        except queue.Full:
            try:
                self._inbox.get_nowait()
            except queue.Empty:
                pass
            self._inbox.put_nowait(packet)
            self._dropped += 1
            if self._dropped % 100 == 1:
                log.warning("ViolenceClassifier behind — {} frames dropped so far", self._dropped)
        out = []
        while not self._outbox.empty():
            out.append(self._outbox.get_nowait())
        return out

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                packet = self._inbox.get(timeout=0.5)
            except queue.Empty:
                continue
            try:
                alert = self.process(packet)
            except Exception as exc:
                log.exception("ViolenceClassifier failed on {}: {}", packet.camera_id, exc)
                continue
            if alert:
                self._outbox.put(alert)

    # ── worker: one frame ─────────────────────────────────────────────────────

    def detect_poses(self, frame: np.ndarray) -> list[tuple[list[int], np.ndarray]]:
        blob, r, left, top = letterbox(frame, self.cfg.violence_pose_size)
        raw = self._pose.run(None, {self._pose.get_inputs()[0].name: blob})[0]
        return decode_pose(raw, r, left, top, self.cfg.violence_pose_conf)

    def predict(self, window: np.ndarray) -> float:
        x = ((window - self._mean) / self._std)[None].astype(np.float32)
        logit = float(np.ravel(self._gru.run(None, {self._gru.get_inputs()[0].name: x})[0])[0])
        return float(1.0 / (1.0 + np.exp(-logit)))

    def process(self, packet: TrackPacket) -> AlertCandidate | None:
        cam = packet.camera_id
        persons = [t for t in packet.tracks if t.class_label == "person"]
        frame_dict: dict[int, np.ndarray] = {}
        if persons:
            free = {t.track_id: t for t in persons}
            for box, kp in self.detect_poses(packet.frame):
                best = max(free.values(), key=lambda t: self.iou(box, t.bbox), default=None)
                if best is not None and self.iou(box, best.bbox) >= _MATCH_IOU:
                    frame_dict[best.track_id] = kp
                    del free[best.track_id]
        feat, self._prev[cam] = extract_frame_features(frame_dict, self._prev[cam])
        win = self._window[cam]
        win.append(feat)
        if len(win) < win.maxlen:
            return None

        prob = self.predict(np.stack(win))
        hist = self._hist[cam]
        hist.append(prob > self.cfg.violence_score)
        run = longest_run(hist)
        log.debug("[{}] violence p={:.3f} people={} run={}/{}", cam, prob, int(feat[0]), run, len(hist))

        last = self._last_alert.get(cam)
        involved = [t for t in persons if t.track_id in frame_dict]
        # No matched person in this frame → wait for one (history is kept), so an
        # alert always names who is involved and has a real bbox.
        # Below violence_min_confidence the deduplicator drops it anyway — don't
        # start the cooldown for an alert nobody will see.
        if run < self.cfg.violence_min_consecutive or not involved or prob < self.cfg.violence_min_confidence or (
                last is not None and time.time() - last < self.cfg.violence_cooldown_s):
            return None
        self._last_alert[cam] = time.time()
        return self._build_alert(packet, prob, involved, list(hist), run)

    # ── alert construction ────────────────────────────────────────────────────

    def _build_alert(self, packet, prob, involved, history, run) -> AlertCandidate:
        cam = packet.camera_id
        now = datetime.now()
        H, W = packet.frame.shape[:2]
        bbox = [min(t.bbox[0] for t in involved), min(t.bbox[1] for t in involved),
                max(t.bbox[2] for t in involved), max(t.bbox[3] for t in involved)]
        bw, bh = max(bbox[2] - bbox[0], 1), max(bbox[3] - bbox[1], 1)
        cx, cy = (bbox[0] + bbox[2]) // 2, (bbox[1] + bbox[3]) // 2
        severity = "critical" if prob >= 0.90 else "high" if prob >= 0.75 else "medium"

        verdict = ThresholdVerdict(
            window_size=self.cfg.violence_history,
            frames_in_violation=run,
            frames_evaluated=len(history),
            raw_score=round(prob, 4),
            threshold=self.cfg.violence_score,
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
            class_label="violence",
            detection_score=round(prob, 4),
            camera_id=cam,
            camera_label=self.camera_labels.get(cam) or cam,
            frame_width=W,
            frame_height=H,
            track_first_seen_frame=packet.frame_id,
            severity=severity,
        )
        alert = AlertCandidate(
            schema_version=SCHEMA_VERSION,
            camera_id=cam,
            frame_id=packet.frame_id,
            timestamp=packet.timestamp,
            event_type=self.event_type,
            track_id=-1,
            confidence=round(prob, 4),
            zone_id=cam,
            embeddings=AlertEmbeddings(),
            meta=meta,
            extra={"involved_ids": [t.track_id for t in involved]},
        )
        object.__setattr__(alert, "_frame", packet.frame)
        log.warning("ALERT violence | cam={} p={:.3f} people={} run={}/{} severity={}",
                    cam, prob, len(involved), run, len(history), severity)
        return alert
