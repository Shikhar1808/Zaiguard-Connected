"""
inference/backbone.py

Backbone inference thread.
Consumes FramePackets → ONNX detection → supervision ByteTrack → TrackPackets.

Fan-out
-------
Every processed TrackPacket is pushed to BOTH:
  - QueueBus.tracks         (classifier chain)
  - QueueBus.preview_frames (preview renderer — non-blocking, drop if full)

PASSTHROUGH mode
----------------
If no ONNX model is found at the configured path, this thread emits
TrackPackets with an empty tracks list. The rest of the pipeline keeps
running — classifiers simply never fire. This lets you test ingestion,
sampling, and the preview window without a model.
"""

from __future__ import annotations

import queue
import threading
import time
import warnings
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import supervision as sv

from core.config_loader import ThresholdConfig
from core.logger import log
from core.packets import FramePacket, SceneFeatures, TrackBox, TrackPacket

COCO_LABELS: dict[int, str] = {
    0: "person",
    15: "dog",   # cat (fallback)
    16: "dog",   # dog
    17: "dog",   # horse (fallback)
    18: "dog",   # sheep (fallback)
    19: "dog",   # cow (YOLOv8 often predicts street dogs as cow due to color/build)
    1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck",   # road_accident needs vehicle tracks
}
_DOG_FALLBACK = {15, 17, 18, 19}
ALLOWED_CLASS_IDS: set[int] = {0, 1, 2, 3, 5, 7, 15, 16, 17, 18, 19}  # person, vehicles, dogs (incl. animal fallbacks)

try:
    import onnxruntime as ort
    _ORT_OK = True
except ImportError:
    _ORT_OK = False
    log.warning("onnxruntime not installed — backbone in PASSTHROUGH mode")


def _session_options(cfg: ThresholdConfig | None = None):
    # Default options give every session a full-size spinning thread pool; with
    # 3+ sessions in one process they fight over the CPU (pose+GRU 511 ms → 71 ms).
    so = ort.SessionOptions()
    so.add_session_config_entry("session.intra_op.allow_spinning", "0")
    so.intra_op_num_threads = getattr(cfg, "onnx_intra_threads", 4) if cfg else 4
    so.inter_op_num_threads = 1
    return so


_DLLS_PRELOADED = False


def _build_session(model_path: str, cfg: ThresholdConfig | None = None):
    """
    Build an ONNX Runtime session, preferring CUDA and falling back to CPU.
    Never raises — any failure (missing DLLs, missing API, missing model)
    results in either a CPU session or None (PASSTHROUGH mode).
    """
    global _DLLS_PRELOADED
    if not _ORT_OK:
        return None
    if not Path(model_path).exists():
        log.warning("No ONNX model at '{}' — PASSTHROUGH mode", model_path)
        return None

    try:
        available = ort.get_available_providers()
    except AttributeError:
        available = []

    if "CUDAExecutionProvider" in available:
        try:
            if not _DLLS_PRELOADED and hasattr(ort, "preload_dlls"):
                ort.preload_dlls()          # CUDA/cuDNN from the nvidia-* pip wheels
                _DLLS_PRELOADED = True
            sess = ort.InferenceSession(
                model_path, sess_options=_session_options(cfg),
                providers=[("CUDAExecutionProvider", {"device_id": 0}),
                           "CPUExecutionProvider"],
            )
            if sess.get_providers()[0] == "CUDAExecutionProvider":
                log.info("ONNX loaded on GPU (CUDA) | {}", model_path)
            else:
                log.warning("ONNX: CUDA unavailable (DLLs missing?) — running on CPU | {}", model_path)
            return sess
        except Exception as exc:
            log.warning("ONNX CUDA init failed ({}) — falling back to CPU", exc)

    sess = ort.InferenceSession(model_path, sess_options=_session_options(cfg),
                                providers=["CPUExecutionProvider"])
    log.warning("ONNX loaded on CPU | {}", model_path)
    return sess


def _preprocess(frame: np.ndarray, size: tuple) -> tuple[np.ndarray, float, float]:
    H, W = frame.shape[:2]
    resized = cv2.cvtColor(cv2.resize(frame, size), cv2.COLOR_BGR2RGB)   # YOLO was trained on RGB
    blob = resized.astype(np.float32) / 255.0
    blob = blob.transpose(2, 0, 1)[np.newaxis]
    return blob, W / size[0], H / size[1]


def _postprocess_standard(boxes, scores, labels, sx, sy, conf_thr, nms_iou, allowed_classes=ALLOWED_CLASS_IDS):
    labels_int = labels.astype(int)
    mask = (scores >= conf_thr) & np.isin(labels_int, list(allowed_classes))
    boxes, scores, labels = boxes[mask], scores[mask], labels_int[mask]
    if len(boxes) == 0:
        return np.empty((0, 4)), np.empty(0), np.empty(0, dtype=int)
    if sx != 1.0 or sy != 1.0:
        boxes[:, [0, 2]] *= sx
        boxes[:, [1, 3]] *= sy
    keep: list[int] = []
    for cls in np.unique(labels):
        idx = np.where(labels == cls)[0]
        b = boxes[idx]
        xywh = np.column_stack([b[:, 0], b[:, 1], b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]])   # NMSBoxes wants x,y,w,h
        nms_idx = cv2.dnn.NMSBoxes(
            xywh.tolist(), scores[idx].astype(float).tolist(), conf_thr, nms_iou,
        )
        if len(nms_idx):
            keep.extend(idx[np.array(nms_idx).flatten()])
    return boxes[keep], scores[keep], labels[keep].astype(int)


def _postprocess_yolov8(raw, sx, sy, conf_thr, nms_iou, allowed_classes=ALLOWED_CLASS_IDS):
    pred = raw[0]
    # Drop weak boxes before the costly per-box argmax (8400 → a few); same detections
    pred = pred[:, np.flatnonzero(pred[4:].max(axis=0) >= conf_thr)].T
    xywh = pred[:, :4]
    cls_scores = pred[:, 4:]
    labels = cls_scores.argmax(axis=1)
    scores = cls_scores[np.arange(len(labels)), labels]
    boxes = np.zeros_like(xywh)
    boxes[:, 0] = xywh[:, 0] - xywh[:, 2] / 2
    boxes[:, 1] = xywh[:, 1] - xywh[:, 3] / 2
    boxes[:, 2] = xywh[:, 0] + xywh[:, 2] / 2
    boxes[:, 3] = xywh[:, 1] + xywh[:, 3] / 2
    # Normalize any quadruped animal class ID to standard dog class ID 16
    labels_mapped = np.where(np.isin(labels, list(_DOG_FALLBACK)), 16, labels)
    # model-space xyxy; _postprocess_standard scales to frame pixels (once)
    return _postprocess_standard(boxes, scores, labels_mapped.astype(float),
                                  sx, sy, conf_thr, nms_iou, allowed_classes=allowed_classes)


def _postprocess_end2end(raw, sx, sy, conf_thr, nms_iou, allowed_classes=ALLOWED_CLASS_IDS):
    """
    NMS-free end-to-end heads (YOLO26 / YOLOv10 ONNX export): output is
    (1, N, 6) rows of [x1, y1, x2, y2, score, class_id] in input pixels.
    """
    pred = raw[0]
    labels = pred[:, 5].astype(int)
    labels_mapped = np.where(np.isin(labels, [15, 16, 17, 18, 19]), 16, labels)
    return _postprocess_standard(pred[:, :4].copy(), pred[:, 4], labels_mapped.astype(float),
                                  sx, sy, conf_thr, nms_iou, allowed_classes={0, 16})


def _to_track_boxes(
    det: sv.Detections,
    W: int,
    H: int,
) -> list[TrackBox]:
    """
    Convert supervision Detections object to a list of TrackBox objects.
    """
    if det.tracker_id is None or len(det) == 0:
        return []
    result = []
    for i in range(len(det)):
        cls_id = int(det.class_id[i]) if det.class_id is not None else 0
        if cls_id not in ALLOWED_CLASS_IDS:
            continue
        if cls_id in _DOG_FALLBACK:
            cls_id = 16
        x1, y1, x2, y2 = (int(v) for v in det.xyxy[i])
        score  = float(det.confidence[i]) if det.confidence is not None else 0.0
        tid    = int(det.tracker_id[i])
        w_b = max(x2 - x1, 1)
        h_b = max(y2 - y1, 1)
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        result.append(TrackBox(
            track_id=tid,
            bbox=[x1, y1, x2, y2],
            bbox_norm=[round(x1/W, 4), round(y1/H, 4), round(x2/W, 4), round(y2/H, 4)],
            score=round(score, 4),
            class_id=cls_id,
            class_label="dog" if cls_id == 16 else COCO_LABELS.get(cls_id, str(cls_id)),
            centroid=[cx, cy],
            centroid_norm=[round(cx/W, 4), round(cy/H, 4)],
            area_px=w_b * h_b,
            aspect_ratio=round(w_b / h_b, 3),
        ))
    return result


def _build_scene(tracks: list[TrackBox], H: int, W: int, motion_score: float = 0.0,
                 speeds: list[float] | None = None) -> SceneFeatures:
    n = sum(1 for t in tracks if t.class_label == "person")
    return SceneFeatures(
        track_count=len(tracks),
        person_count=n,
        mean_speed_px_per_s=round(float(np.mean(speeds)), 2) if speeds else 0.0,
        frame_motion_score=motion_score,
        crowd_density=round(n / max(H * W, 1) * 1_000_000, 4),
    )


def _track_speeds(last: dict, tracks: list[TrackBox], t: float) -> list[float]:
    """Centroid speed (px/s) per track since its previous sample; updates *last* in place."""
    speeds = []
    for tr in tracks:
        prev = last.get(tr.track_id)
        if prev is not None and t > prev[0]:
            speeds.append(float(np.hypot(tr.centroid[0] - prev[1], tr.centroid[1] - prev[2])) / (t - prev[0]))
        last[tr.track_id] = (t, tr.centroid[0], tr.centroid[1])
    for tid in set(last) - {tr.track_id for tr in tracks}:
        del last[tid]                      # forget tracks that left the frame
    return speeds


class BackboneInference(threading.Thread):
    def __init__(
        self,
        in_queue: queue.Queue,
        out_queue: queue.Queue,
        thresholds: ThresholdConfig,
        stop_event: threading.Event,
        preview_queue: queue.Queue | None = None,
        frame_sink=None,                 # callable(TrackPacket), e.g. EvidenceRecorder.push
        sample_fps: dict[str, int] | None = None,     # per camera; missing = motion_sample_fps
    ) -> None:
        super().__init__(name="backbone-inference", daemon=True)
        self.in_queue      = in_queue
        self.out_queue     = out_queue
        self.preview_queue = preview_queue
        self.frame_sink    = frame_sink
        self.sample_fps    = sample_fps or {}
        self._failed       = 0           # frames skipped because of an error
        self.cfg           = thresholds
        self.stop_event    = stop_event
        self._session      = None
        self._input_wh     = tuple(thresholds.backbone_input_size)
        self._trackers: dict[str, sv.ByteTrack] = {}
        self._last_pos: dict[str, dict] = {}        # cam → track_id → (t, cx, cy)

    def _get_tracker(self, camera_id: str) -> sv.ByteTrack:
        if camera_id not in self._trackers:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", FutureWarning)
                self._trackers[camera_id] = sv.ByteTrack(
                    track_activation_threshold=self.cfg.backbone_conf,
                    lost_track_buffer=30,
                    minimum_matching_threshold=0.8,
                    # sets how many updates a lost track survives (~1 s at the configured rate)
                    frame_rate=self.sample_fps.get(camera_id, self.cfg.motion_sample_fps),
                )
        return self._trackers[camera_id]

    def _frame_failed(self, packet: FramePacket, exc: Exception) -> None:
        # shortcut: the count isn't locked across the two threads; only the log cadence depends on it
        self._failed += 1
        if self._failed % 100 == 1:          # first, then every 100th: visible without flooding the log
            log.exception("[{}] Frame skipped, detection error ({} so far): {}",
                          packet.camera_id, self._failed, exc)

    def _prepare_loop(self, ready: queue.Queue) -> None:
        """Preprocess the next frames while the model runs (one thread, so order is kept)."""
        while not self.stop_event.is_set():
            try:
                packet: FramePacket = self.in_queue.get(timeout=0.5)
            except queue.Empty:
                continue
            try:
                item = (packet, _preprocess(packet.frame, self._input_wh) if self._session is not None else None)
            except Exception as exc:
                self._frame_failed(packet, exc)
                continue
            while not self.stop_event.is_set():
                try:
                    ready.put(item, timeout=0.5)
                    break
                except queue.Full:
                    continue

    def _run_model(self, frame: np.ndarray, prepared=None):
        blob, sx, sy = prepared or _preprocess(frame, self._input_wh)
        inputs = {self._session.get_inputs()[0].name: blob}
        outputs = self._session.run(None, inputs)
        if len(outputs) == 1 and outputs[0].ndim == 3 and outputs[0].shape[2] == 6:
            return _postprocess_end2end(outputs[0], sx, sy,
                                         self.cfg.backbone_conf, self.cfg.backbone_nms_iou)
        if len(outputs) == 1 and outputs[0].ndim == 3:
            return _postprocess_yolov8(outputs[0], sx, sy,
                                        self.cfg.backbone_conf, self.cfg.backbone_nms_iou)
        return _postprocess_standard(outputs[0], outputs[1], outputs[2],
                                      sx, sy, self.cfg.backbone_conf, self.cfg.backbone_nms_iou)

    def run(self) -> None:
        self._session = _build_session(self.cfg.backbone_model, self.cfg)
        mode = "ONNX" if self._session else "PASSTHROUGH"
        log.info("BackboneInference started | mode={} input={}", mode, self._input_wh)

        # Embedding creation feature disabled for current integration

        ready: queue.Queue = queue.Queue(maxsize=2)      # small: each waiting frame adds delay
        threading.Thread(target=self._prepare_loop, args=(ready,),
                         name="backbone-preprocess", daemon=True).start()

        while not self.stop_event.is_set():
            try:
                packet, prepared = ready.get(timeout=0.5)
            except queue.Empty:
                continue

            try:
                self._process(packet, prepared)
            except Exception as exc:
                self._frame_failed(packet, exc)

        log.info("BackboneInference stopped")

    def _process(self, packet: FramePacket, prepared) -> None:
        cam_id  = packet.camera_id
        frame   = packet.frame
        H, W    = frame.shape[:2]
        tracker = self._get_tracker(cam_id)

        t0 = time.monotonic()
        if self._session is not None:
            boxes, scores, labels = self._run_model(frame, prepared)
        else:
            boxes  = np.empty((0, 4), dtype=np.float32)
            scores = np.empty(0, dtype=np.float32)
            labels = np.empty(0, dtype=int)

        if len(boxes):
            det = sv.Detections(
                xyxy=boxes.astype(np.float32),
                confidence=scores.astype(np.float32),
                class_id=labels.astype(int),
            )
            det = tracker.update_with_detections(det)
        else:
            det = sv.Detections.empty()

        tracks = _to_track_boxes(det, W, H)
        ms     = (time.monotonic() - t0) * 1000
        log.debug("[{}] {:.1f}ms  {} tracks", cam_id, ms, len(tracks))

        out = TrackPacket(
            camera_id=cam_id,
            frame_id=packet.frame_id,
            timestamp=packet.timestamp,
            frame=frame,
            frame_shape=[H, W, frame.shape[2]],
            tracks=tracks,
            scene_features=_build_scene(
                tracks, H, W, packet.motion_score,
                _track_speeds(self._last_pos.setdefault(cam_id, {}), tracks, packet.timestamp)),
        )

        try:
            self.out_queue.put_nowait(out)
        except queue.Full:
            log.debug("[{}] tracks queue full — dropped", cam_id)

        if self.preview_queue is not None:
            try:
                self.preview_queue.put_nowait(out)
            except queue.Full:
                pass

        if self.frame_sink is not None:
            try:
                self.frame_sink(out)
            except Exception as exc:
                log.debug("frame_sink failed: {}", exc)
