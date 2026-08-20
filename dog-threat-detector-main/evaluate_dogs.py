"""
evaluate_dogs.py
----------------
Uses the trained YOLOv11m model to detect dogs from a video, draw bounding
boxes, and log per-frame detection statistics at the end.

Usage (inside Docker):
    python evaluate_dogs.py test_2.mp4

Output:
    - dog_output.mp4  : annotated video
    - accuracy_log.txt: per-frame confidence and summary accuracy report
"""

import cv2
import math
import os
import sys
import numpy as np
from ultralytics import YOLO

# ─────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────
MODEL_PATH      = "yolo11m.pt"
DOG_CLASS_ID    = 16          # COCO class 16 = dog
CONF_THRESHOLD  = 0.25        # minimum confidence to count as a detection
OUTPUT_VIDEO    = "dog_output.mp4"
LOG_FILE        = "accuracy_log.txt"
REPORT_EVERY    = 30          # print progress every N frames


def draw_dog_boxes(frame, boxes, confs):
    """Draw bounding boxes and confidence scores on the frame."""
    for box, conf in zip(boxes, confs):
        x1, y1, x2, y2 = map(int, box)
        label = f"Dog {conf:.2f}"
        # Green box
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 200, 50), 2)
        # Dark background for text readability
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        cv2.rectangle(frame, (x1, y1 - th - 8), (x1 + tw + 4, y1), (0, 200, 50), -1)
        cv2.putText(frame, label, (x1 + 2, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
    return frame


def main(source):
    # ── Suppress Qt in headless environments ──
    if os.environ.get("SHOW_GUI", "0") != "1":
        os.environ["QT_QPA_PLATFORM"] = "offscreen"

    print(f"\n{'='*55}")
    print(f"  Dog Detection Evaluation")
    print(f"  Model     : {MODEL_PATH}")
    print(f"  Source    : {source}")
    print(f"  Conf Thr  : {CONF_THRESHOLD}")
    print(f"{'='*55}\n")

    model = YOLO(MODEL_PATH)

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open video: {source}")
        sys.exit(1)

    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps    = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out    = cv2.VideoWriter(OUTPUT_VIDEO, fourcc, fps, (width, height))

    # ── Per-frame tracking variables ──
    frame_count          = 0
    frames_with_dog      = 0          # frames where ≥1 dog detected
    total_detections     = 0          # total dog boxes across all frames
    all_confidences      = []         # every individual detection confidence
    per_frame_log        = []         # (frame_no, n_dogs, avg_conf)

    print(f"Processing video ({total_frames} frames @ {fps:.1f} fps)...\n")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1

        # Run detection (no tracker needed – pure detection for accuracy eval)
        results = model(frame, classes=[DOG_CLASS_ID],
                        conf=CONF_THRESHOLD, verbose=False)

        dog_boxes = []
        dog_confs = []

        if results and results[0].boxes is not None:
            for box_data in results[0].boxes:
                conf = float(box_data.conf.cpu())
                dog_boxes.append(box_data.xyxy.cpu().numpy()[0])
                dog_confs.append(conf)

        # Accumulate stats
        n = len(dog_boxes)
        if n > 0:
            frames_with_dog  += 1
            total_detections += n
            all_confidences.extend(dog_confs)
            avg_conf = np.mean(dog_confs)
        else:
            avg_conf = 0.0

        per_frame_log.append((frame_count, n, avg_conf))

        # Draw and write frame
        frame = draw_dog_boxes(frame, dog_boxes, dog_confs)

        # Overlay frame stats
        overlay = f"Frame {frame_count}/{total_frames}  Dogs: {n}"
        cv2.putText(frame, overlay, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        out.write(frame)

        if frame_count % REPORT_EVERY == 0:
            print(f"  Processed {frame_count}/{total_frames} frames | "
                  f"Dogs this batch avg: {avg_conf:.2f}")

    cap.release()
    out.release()

    # ─────────────────────────────────────────
    # Compute Summary Accuracy Metrics
    # ─────────────────────────────────────────
    detection_rate    = frames_with_dog / frame_count * 100 if frame_count else 0.0
    avg_conf_overall  = np.mean(all_confidences) * 100 if all_confidences else 0.0
    avg_conf_std      = np.std(all_confidences)  * 100 if all_confidences else 0.0
    avg_dogs_per_frame = total_detections / frame_count if frame_count else 0.0

    report_lines = [
        "=" * 55,
        "  DOG DETECTION EVALUATION REPORT",
        "=" * 55,
        f"  Video source          : {source}",
        f"  Model                 : {MODEL_PATH}",
        f"  Confidence threshold  : {CONF_THRESHOLD}",
        "-" * 55,
        f"  Total frames processed: {frame_count}",
        f"  Frames with ≥1 dog    : {frames_with_dog}",
        f"  Detection rate        : {detection_rate:.2f}%",
        f"  Total dog detections  : {total_detections}",
        f"  Avg dogs per frame    : {avg_dogs_per_frame:.2f}",
        "-" * 55,
        f"  Avg confidence score  : {avg_conf_overall:.2f}%",
        f"  Confidence std dev    : {avg_conf_std:.2f}%",
        "=" * 55,
        "",
        "Per-Frame Log (frame, num_dogs, avg_conf):",
        "-" * 55,
    ]

    for (fno, nd, ac) in per_frame_log:
        report_lines.append(f"  Frame {fno:>5} | Dogs: {nd} | Conf: {ac:.4f}")

    # Print to terminal
    print()
    for line in report_lines[:16]:   # print summary section only to terminal
        print(line)

    # Write full log to file
    with open(LOG_FILE, "w") as f:
        f.write("\n".join(report_lines))

    print(f"\n  Full per-frame log saved to '{LOG_FILE}'")
    print(f"  Annotated video saved to    '{OUTPUT_VIDEO}'")
    print("=" * 55)


if __name__ == "__main__":
    source = sys.argv[1] if len(sys.argv) > 1 else "test_2.mp4"
    if source.isdigit():
        source = int(source)
    main(source)
