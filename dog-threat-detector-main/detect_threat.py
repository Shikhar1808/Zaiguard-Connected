"""
detect_threat.py

Real-Time Canine Threat, Lunging & Overlap Detection (Enhanced Version).

Features:
1. Multi-Subject Tracking (Dog + Human) using fine-tuned YOLO11s / YOLO26s.
2. Animal Fallback Mapping (COCO cat/cow/horse/sheep -> dog) to prevent missed street dogs.
3. Kinematic Behavior Analysis:
   - Sudden acceleration / lunging (> 10.0 px/frame^2)
   - Thrashing / violent shaking (aspect-ratio variance > 0.03)
4. Spatial Overlap & Proximity Margin (35px boundary).
5. Dynamic Risk Score (0-100) and multi-level color visual feedback.
6. Optional direct dispatch to ZaiGuard Alert Engine (POST /events).
"""

from __future__ import annotations

import argparse
import collections
from collections import deque
from datetime import datetime, timezone
import math
import os
import sys
import cv2
import numpy as np
import requests
from ultralytics import YOLO

# Quadruped / Canine class IDs in COCO
DOG_CLASS_IDS = {15, 16, 17, 18, 19}
ALLOWED_CLASSES = [0] + list(DOG_CLASS_IDS)


def check_overlap(box1: list[int] | np.ndarray, box2: list[int] | np.ndarray, margin: int = 35) -> bool:
    """Check if two bounding boxes intersect or are in close proximity."""
    x_left   = max(box1[0] - margin, box2[0])
    y_top    = max(box1[1] - margin, box2[1])
    x_right  = min(box1[2] + margin, box2[2])
    y_bottom = min(box1[3] + margin, box2[3])
    return x_right >= x_left and y_bottom >= y_top


class DogTracker:
    def __init__(self, accel_thresh: float = 10.0, ar_var_thresh: float = 0.03) -> None:
        self.accel_thresh = accel_thresh
        self.ar_var_thresh = ar_var_thresh
        self.history = collections.defaultdict(lambda: {
            "centroids": deque(maxlen=10),
            "aspect_ratios": deque(maxlen=10)
        })

    def update(self, track_id: int, bbox: list[int] | np.ndarray) -> None:
        x1, y1, x2, y2 = bbox
        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0
        w = max(x2 - x1, 1)
        h = max(y2 - y1, 1)
        ar = w / float(h)
        
        self.history[track_id]["centroids"].append((cx, cy))
        self.history[track_id]["aspect_ratios"].append(ar)

    def is_threat(self, track_id: int) -> tuple[bool, int, float, float]:
        hist = self.history[track_id]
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
        
        # Calculate dynamic risk score (0-100)
        accel_score = min(100.0, (max_accel / self.accel_thresh) * 50.0)
        ar_score = min(100.0, (ar_var / self.ar_var_thresh) * 50.0)
        risk_score = min(100, int(accel_score + ar_score))
        
        threat = (max_accel >= self.accel_thresh) or (ar_var >= self.ar_var_thresh) or (risk_score >= 40)
        return threat, risk_score, max_accel, ar_var


def send_alert_engine_event(url: str, camera_id: str, dog_id: int, person_id: int | None, risk_score: int, conf: float) -> None:
    """Non-blocking attempt to send event to ZaiGuard Alert Engine."""
    try:
        # Track IDs come from YOLO as numpy ints, which json cannot serialize
        dog_id = int(dog_id)
        person_id = int(person_id) if person_id is not None else None
        payload = {
            "pipeline": "dog_attack",
            "raw_confidence": float(conf),
            "camera_id": camera_id,
            "zone_id": camera_id,
            "zone_label": "Dog Detection Feed",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "frame_ref": None,
            "involved_ids": [dog_id] + ([person_id] if person_id is not None else []),
            "pipeline_features": {
                "severity": "critical" if risk_score >= 75 else "high",
                "risk_score": int(risk_score),
                "dog_track_id": dog_id,
                "person_track_id": person_id,
            }
        }
        requests.post(url, json=payload, timeout=1.0)
    except Exception as exc:
        print(f"[alert-engine] send failed: {exc}")


def main():
    parser = argparse.ArgumentParser(description="Real-Time Canine Threat & Overlap Detection")
    parser.add_argument("source", nargs="?", default="output.mp4", help="Video file or camera index")
    parser.add_argument("--model", default="yolo11s.pt", help="Path to YOLO model (e.g. yolo11s.pt, yolo26s.pt)")
    parser.add_argument("--output", default="output.mp4", help="Output video path")
    parser.add_argument("--show-gui", action="store_true", help="Show live preview window")
    parser.add_argument("--alert-engine", default=os.environ.get("ALERT_ENGINE_URL", ""), help="Alert Engine URL (e.g. http://localhost:8000/events)")
    parser.add_argument("--conf", type=float, default=0.30, help="Confidence threshold")
    args = parser.parse_args()

    source = int(args.source) if args.source.isdigit() else args.source
    model_path = args.model if os.path.exists(args.model) else ("yolo26s.pt" if os.path.exists("yolo26s.pt") else "yolo11s.pt")

    print(f"Loading YOLO model from '{model_path}'...")
    model = YOLO(model_path)
    tracker = DogTracker(accel_thresh=10.0, ar_var_thresh=0.03)

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"Error: Could not open video source '{source}'")
        sys.exit(1)

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps == 0 or math.isnan(fps):
        fps = 25.0

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(args.output, fourcc, fps, (width, height))

    frame_count = 0
    show_gui = args.show_gui or (os.environ.get("SHOW_GUI", "0") == "1")
    last_alert_time = 0.0

    print(f"Starting threat detection on '{source}'...")
    print(f"Saving processed video to '{args.output}'")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1
        results = model.track(frame, persist=True, classes=ALLOWED_CLASSES, conf=args.conf, verbose=False)

        humans = []
        dogs = []

        if results and results[0].boxes is not None and results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            clss = results[0].boxes.cls.int().cpu().numpy()
            track_ids = results[0].boxes.id.int().cpu().numpy()
            confs = results[0].boxes.conf.cpu().numpy()

            for box, cls_id, track_id, conf in zip(boxes, clss, track_ids, confs):
                if cls_id == 0:
                    humans.append((track_id, box, conf))
                elif cls_id in DOG_CLASS_IDS:
                    dogs.append((track_id, box, conf))
                    tracker.update(track_id, box)

        # Annotate humans
        for h_id, h_box, h_conf in humans:
            x1, y1, x2, y2 = map(int, h_box)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (50, 205, 50), 2)
            cv2.putText(frame, f"#{h_id} Person {h_conf:.2f}", (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

        # Evaluate dogs and interactions
        for track_id, dog_box, dog_conf in dogs:
            overlap = False
            overlapping_person_id = None

            for h_id, h_box, _ in humans:
                if check_overlap(dog_box, h_box, margin=35):
                    overlap = True
                    overlapping_person_id = h_id
                    break

            threat = False
            risk_score = 0
            max_accel = 0.0
            ar_var = 0.0

            if overlap:
                threat, risk_score, max_accel, ar_var = tracker.is_threat(track_id)

            # Colors: Red = Alert/Threat, Orange = Proximity/Overlap, Green = Safe
            if threat:
                color = (0, 0, 255)
                text_alert = "ALERT: ATTACK / LUNGE"
            elif overlap:
                color = (0, 165, 255)
                text_alert = "PROXIMITY"
            else:
                color = (0, 255, 0)
                text_alert = "Safe"

            x1, y1, x2, y2 = map(int, dog_box)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            if overlap or threat:
                text_score = f"RISK SCORE: {risk_score}/100"
                cv2.putText(frame, text_score, (x1, y1 - 32), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)

            cv2.putText(frame, f"#{track_id} Dog [{text_alert}]", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.60, color, 2)

            # Optional Alert Engine dispatch
            if threat and args.alert_engine:
                import time
                now = time.time()
                if now - last_alert_time > 5.0:
                    last_alert_time = now
                    send_alert_engine_event(args.alert_engine, "dog_detector_standalone", track_id, overlapping_person_id, risk_score, float(dog_conf))

        out.write(frame)

        if frame_count % 50 == 0:
            print(f"Processed {frame_count} frames...")

        if show_gui:
            cv2.imshow("Dog Threat Detection", frame)
            if cv2.waitKey(1) & 0xFF in (ord('q'), 27):
                break

    cap.release()
    out.release()
    if show_gui:
        cv2.destroyAllWindows()
    print(f"Inference complete! Output saved to '{args.output}'")


if __name__ == "__main__":
    main()
