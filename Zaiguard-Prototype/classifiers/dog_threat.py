"""
classifiers/dog_threat.py

Real-Time Canine Threat, Lunging & Overlap Detection Classifier.

Integrates behavioral kinematic analysis and spatial intersection logic:
1. Multi-Subject Tracking (Dog + Person)
2. Kinematic Behavior Analysis:
   - Sudden acceleration / lunging (> 15.0 px/frame^2)
   - Thrashing / violent shaking (aspect-ratio variance > 0.05)
3. Human-Dog Overlap Detection:
   - Geometric bounding box intersection
   - Dynamic Risk Score (0-100)
4. Sliding-window temporal validation & cooldown gating.
"""

from __future__ import annotations

import collections
from collections import deque
from datetime import datetime
import math
import time
from typing import Any

import numpy as np

from classifiers.base_classifier import BaseClassifier
from core.config_loader import ThresholdConfig
from core.logger import log
from core.packets import (
    AlertCandidate,
    AlertEmbeddings,
    AlertMeta,
    SceneFeatures,
    ThresholdVerdict,
    TrackBox,
    TrackPacket,
)


class DogThreatClassifier(BaseClassifier):
    """
    Detects aggressive canine behavior and potential human-dog attacks.
    Subclasses BaseClassifier and emits 'dog_attack' AlertCandidate objects.
    """

    event_type: str = "dog_attack"

    def __init__(self, thresholds: ThresholdConfig, threat_head: Any = None,
                 fl_enabled: bool = False) -> None:
        super().__init__()
        self.cfg = thresholds
        # Federated-learning model (federated/threat_head.py); None = rule-only
        self.threat_head = threat_head
        self.fl_enabled = fl_enabled   # extensions.federated.enabled → record FL features

        # Configurable thresholds with safe fallbacks
        self.accel_threshold = getattr(thresholds, "dog_attack_accel_threshold", 15.0)
        self.ar_var_threshold = getattr(thresholds, "dog_attack_ar_var_threshold", 0.05)
        self.window_size = getattr(thresholds, "dog_attack_min_frames", 5)
        self.score_threshold = getattr(thresholds, "dog_attack_score", 0.60)
        self.cooldown_s = getattr(thresholds, "dog_attack_cooldown_s", 30.0)

        # Kinematic history: (camera_id, track_id) -> {centroids: deque, aspect_ratios: deque}
        self._history: dict[tuple[str, int], dict[str, deque]] = collections.defaultdict(
            lambda: {
                "centroids": deque(maxlen=10),
                "aspect_ratios": deque(maxlen=10),
            }
        )

        # Sliding window violation history: (camera_id, dog_track_id) -> deque[bool]
        self._window: dict[tuple[str, int], deque[bool]] = collections.defaultdict(
            lambda: deque(maxlen=self.window_size)
        )

        # Cooldown tracker: (camera_id, dog_track_id) -> timestamp
        self._last_alert: dict[tuple[str, int], float] = {}

        # Track first seen: (camera_id, track_id) -> (first_time, first_frame)
        self._track_first_seen: dict[tuple[str, int], tuple[float, int]] = {}

        # Most recent computed risk scores for external display/preview
        self.active_threats: dict[tuple[str, int], dict[str, Any]] = {}

    # ── helpers ──────────────────────────────────────────────────────────────

    @staticmethod
    def check_overlap(box1: list[int], box2: list[int], margin: int = 35) -> bool:
        """Check if two bounding boxes [x1, y1, x2, y2] intersect or are in close proximity."""
        x_left   = max(box1[0] - margin, box2[0])
        y_top    = max(box1[1] - margin, box2[1])
        x_right  = min(box1[2] + margin, box2[2])
        y_bottom = min(box1[3] + margin, box2[3])
        return x_right >= x_left and y_bottom >= y_top

    def _update_kinematics(self, key: tuple[str, int], track: TrackBox) -> None:
        x1, y1, x2, y2 = track.bbox
        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0
        w = max(x2 - x1, 1)
        h = max(y2 - y1, 1)
        ar = w / float(h)

        hist = self._history[key]
        hist["centroids"].append((cx, cy))
        hist["aspect_ratios"].append(ar)

    def _compute_threat_metrics(self, key: tuple[str, int]) -> tuple[bool, int, float, float]:
        """
        Compute kinematic behavior (acceleration spike & aspect-ratio variance).
        Returns: (is_threat, risk_score, max_accel, ar_var)
        """
        hist = self._history[key]
        centroids = list(hist["centroids"])

        if len(centroids) < 3:
            return False, 0, 0.0, 0.0

        velocities = []
        for i in range(1, len(centroids)):
            dx = centroids[i][0] - centroids[i - 1][0]
            dy = centroids[i][1] - centroids[i - 1][1]
            velocities.append(math.hypot(dx, dy))

        accelerations = []
        for i in range(1, len(velocities)):
            accelerations.append(abs(velocities[i] - velocities[i - 1]))

        max_accel = max(accelerations) if accelerations else 0.0

        ars = list(hist["aspect_ratios"])
        ar_var = float(np.var(ars)) if len(ars) > 1 else 0.0

        # Calculate risk score (0-100)
        accel_score = min(100.0, (max_accel / self.accel_threshold) * 50.0)
        ar_score = min(100.0, (ar_var / self.ar_var_threshold) * 50.0)
        risk_score = min(100, int(accel_score + ar_score))

        is_threat = (max_accel >= self.accel_threshold) or (ar_var >= self.ar_var_threshold)
        return is_threat, risk_score, max_accel, ar_var

    def _in_cooldown(self, key: tuple[str, int]) -> bool:
        last = self._last_alert.get(key)
        return last is not None and (time.time() - last) < self.cooldown_s

    def _evaluate_sliding_window(self, key: tuple[str, int], in_violation: bool) -> ThresholdVerdict:
        win = self._window[key]
        win.append(in_violation)

        viols = sum(1 for v in win if v)
        total = len(win)
        raw_score = viols / max(total, 1)

        cooldown = self._in_cooldown(key)
        passed = (
            total >= max(1, self.window_size // 2)
            and raw_score >= self.score_threshold
            and not cooldown
        )

        return ThresholdVerdict(
            window_size=self.window_size,
            frames_in_violation=viols,
            frames_evaluated=total,
            raw_score=round(raw_score, 3),
            threshold=self.score_threshold,
            passed=passed,
            cooldown_active=cooldown,
            camera_restricted=True,
            schedule_summary="Canine Behavior Kinematics & Overlap Monitor",
        )

    # ── main classify ─────────────────────────────────────────────────────────

    def classify(self, packet: TrackPacket) -> list[AlertCandidate]:
        cam_id = packet.camera_id
        now = datetime.now()
        wall = now.strftime("%H:%M:%S")
        dow = now.strftime("%A")
        dow_idx = now.weekday()

        frame_h = packet.frame_shape[0] if packet.frame_shape else 0
        frame_w = packet.frame_shape[1] if len(packet.frame_shape) > 1 else 0

        # Separate dog and human tracks
        dog_tracks: list[TrackBox] = []
        person_tracks: list[TrackBox] = []

        for t in packet.tracks:
            if t.class_label == "dog" or t.class_id == 16:
                dog_tracks.append(t)
            elif t.class_label == "person" or t.class_id == 0:
                person_tracks.append(t)

        alerts: list[AlertCandidate] = []

        for dog in dog_tracks:
            dog_key = (cam_id, dog.track_id)
            self._update_kinematics(dog_key, dog)

            is_threat, risk_score, max_accel, ar_var = self._compute_threat_metrics(dog_key)

            # Check overlap with any human in the scene
            overlap_detected = False
            overlapping_human: TrackBox | None = None

            for person in person_tracks:
                if self.check_overlap(dog.bbox, person.bbox):
                    overlap_detected = True
                    overlapping_human = person
                    break

            # Cache threat info for preview display
            self.active_threats[dog_key] = {
                "is_threat": is_threat,
                "risk_score": risk_score,
                "overlap": overlap_detected,
                "max_accel": max_accel,
                "ar_var": ar_var,
                "timestamp": packet.timestamp,
            }

            # 8-dim behaviour vector — the FL model's input (see federated/)
            dog_area_norm = dog.area_px / max(frame_w * frame_h, 1)
            if overlapping_human:
                px, py = overlapping_human.centroid
                dx, dy = dog.centroid[0] - px, dog.centroid[1] - py
                person_dist_norm = math.hypot(dx, dy) / max(math.hypot(frame_w, frame_h), 1)
                person_score = overlapping_human.score
            else:
                person_dist_norm = 1.0
                person_score = 0.0
            motion_energy = max_accel * (1.0 + ar_var * 10.0)
            fl_features = [
                float(max_accel), float(ar_var), 1.0 if overlap_detected else 0.0,
                float(dog_area_norm), float(person_dist_norm), float(dog.score),
                float(person_score), float(motion_energy),
            ]

            # Buffer telemetry to Federated Learning Bridge
            if self.fl_enabled:
                try:
                    from federated.fl_bridge import record_threat_event
                    record_threat_event(
                        max_accel=max_accel,
                        ar_var=ar_var,
                        overlap=overlap_detected,
                        dog_conf=dog.score,
                        person_conf=person_score,
                        dog_area_norm=dog_area_norm,
                        person_dist_norm=person_dist_norm,
                        motion_energy=motion_energy,
                        risk_score=risk_score,
                    )
                except Exception:
                    pass
            # Violation condition: Human-Dog overlap/proximity WITH threat kinematics or risk score >= 35
            in_violation = overlap_detected and (is_threat or risk_score >= 35)

            verdict = self._evaluate_sliding_window(dog_key, in_violation)

            if not verdict.passed:
                continue

            # Alert triggered!
            self._last_alert[dog_key] = time.time()

            # Confidence based on detection score and risk score
            human_score = overlapping_human.score if overlapping_human else 0.8
            base_conf = (dog.score + human_score) / 2.0
            confidence = round(min(1.0, max(0.60, base_conf * (0.4 + (risk_score / 100.0) * 0.6))), 3)

            # Blend in the federated model's threat probability, if loaded
            fl_prob = None
            if self.threat_head is not None:
                blended, fl_prob = self.threat_head.blend(confidence, fl_features)
                confidence = round(min(1.0, max(0.0, blended)), 3)

            # Spatial & Temporal Embeddings
            cx, cy = dog.centroid_norm
            x1, y1, x2, y2 = dog.bbox_norm
            w = round(x2 - x1, 4)
            h = round(y2 - y1, 4)
            spatial_emb = [cx, cy, w, h, round(w * h, 6), dog.aspect_ratio]

            h_rad = 2 * math.pi * now.hour / 24.0
            d_rad = 2 * math.pi * dow_idx / 7.0
            temporal_emb = [
                round(math.sin(h_rad), 6),
                round(math.cos(h_rad), 6),
                round(math.sin(d_rad), 6),
                round(math.cos(d_rad), 6),
            ]

            # Determine severity
            severity = "critical" if risk_score >= 75 or confidence >= 0.85 else "high"

            meta = AlertMeta(
                bbox=dog.bbox,
                bbox_norm=dog.bbox_norm,
                centroid=dog.centroid,
                centroid_norm=dog.centroid_norm,
                area_px=dog.area_px,
                aspect_ratio=dog.aspect_ratio,
                wall_time=wall,
                hour_of_day=now.hour,
                day_of_week=dow,
                schedule_summary="Canine Behavior Kinematics & Overlap Monitor",
                violation_history=list(self._window[dog_key]),
                threshold_verdict=verdict,
                scene=packet.scene_features,
                class_label="dog_attack",
                detection_score=dog.score,
                camera_id=cam_id,
                camera_label=cam_id,
                frame_width=frame_w,
                frame_height=frame_h,
                track_duration_s=0.0,
                track_first_seen_frame=packet.frame_id,
                severity=severity,
            )

            extra_data = {
                "risk_score": risk_score,
                "max_accel": round(max_accel, 2),
                "ar_variance": round(ar_var, 4),
                "dog_track_id": dog.track_id,
                "person_track_id": overlapping_human.track_id if overlapping_human else None,
                "overlap": overlap_detected,
            }
            if fl_prob is not None:
                extra_data["fl_threat_prob"] = round(fl_prob, 4)
                extra_data["fl_model_loaded_at"] = self.threat_head.loaded_at

            candidate = AlertCandidate(
                camera_id=cam_id,
                frame_id=packet.frame_id,
                timestamp=packet.timestamp,
                event_type=self.event_type,
                track_id=dog.track_id,
                confidence=confidence,
                zone_id=cam_id,
                embeddings=AlertEmbeddings(
                    spatial_embedding=spatial_emb,
                    temporal_embedding=temporal_emb,
                ),
                meta=meta,
                extra=extra_data,
            )

            log.warning(
                "[{}] DOG THREAT DETECTED | dog_id={} person_id={} risk={}/100 accel={:.1f} conf={:.3f}",
                cam_id,
                dog.track_id,
                extra_data["person_track_id"],
                risk_score,
                max_accel,
                confidence,
            )
            alerts.append(candidate)

        return alerts
