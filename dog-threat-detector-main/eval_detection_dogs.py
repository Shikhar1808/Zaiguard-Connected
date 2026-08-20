"""
eval_detection_dogs.py
-----------------------
Evaluates YOLOv11m against the Detection Dogs COCO-format dataset.
Computes Precision, Recall, F1, and mAP@0.5 from scratch.

Usage:
    python eval_detection_dogs.py

The script reads images and labels from the dataset directory and
runs the model directly — no Docker needed.
"""

import json
import os
import cv2
import numpy as np
from pathlib import Path
from ultralytics import YOLO

# ─────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────
DATASET_DIR  = r"C:\Users\sundr\Vaibhav\Coding\dog_behaviour_detector\data\train-detection-dogs"
ANNOT_FILE   = os.path.join(DATASET_DIR, "_annotations.coco.json")
MODEL_PATH   = r"C:\Users\sundr\Vaibhav\Coding\dog-tracking\yolo11m.pt"

COCO_DOG_CAT_ID = 1          # category_id for "Dog" in this COCO file
YOLO_DOG_CLASS  = 16         # COCO class 16 = dog in YOLOv11 (COCO-pretrained)
CONF_THRESH     = 0.25       # minimum confidence for a predicted box
IOU_THRESH      = 0.50       # IoU threshold for a TP match


# ─────────────────────────────────────────────
# Helper: IoU between two XYXY boxes
# ─────────────────────────────────────────────
def iou(boxA, boxB):
    """
    boxA, boxB: [x1, y1, x2, y2]
    """
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    interW = max(0, xB - xA)
    interH = max(0, yB - yA)
    inter  = interW * interH

    areaA = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    areaB = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
    union  = areaA + areaB - inter

    return inter / union if union > 0 else 0.0


# ─────────────────────────────────────────────
# Load COCO annotations
# ─────────────────────────────────────────────
def load_coco(annot_path, dog_cat_id):
    """
    Returns:
        image_info  : {image_id: {"file_name": ..., "w": ..., "h": ...}}
        gt_boxes    : {image_id: [[x1,y1,x2,y2], ...]}   (XYXY, absolute pixels)
    """
    with open(annot_path) as f:
        data = json.load(f)

    image_info = {}
    for img in data["images"]:
        image_info[img["id"]] = {
            "file_name": img["file_name"],
            "w": img["width"],
            "h": img["height"],
        }

    gt_boxes = {img_id: [] for img_id in image_info}
    for ann in data["annotations"]:
        if ann["category_id"] != dog_cat_id:
            continue
        # COCO bbox is [x, y, w, h]
        x, y, w, h = [float(v) for v in ann["bbox"]]
        x2, y2 = x + w, y + h
        gt_boxes[ann["image_id"]].append([x, y, x2, y2])

    return image_info, gt_boxes


# ─────────────────────────────────────────────
# Precision / Recall / F1 / AP calculator
# ─────────────────────────────────────────────
def compute_ap(recalls, precisions):
    """11-point interpolated AP (VOC-style)."""
    ap = 0.0
    for thr in np.linspace(0, 1, 11):
        p_at_r = [p for r, p in zip(recalls, precisions) if r >= thr]
        ap += max(p_at_r) if p_at_r else 0.0
    return ap / 11.0


def evaluate(model, image_info, gt_boxes, dataset_dir,
             conf_thresh, iou_thresh, yolo_class):
    """
    Run the model on every image, match predictions to ground truth,
    and accumulate TP/FP/FN counts.

    Returns a dict with per-image and aggregate metrics.
    """
    all_predictions = []   # (image_id, conf, is_tp)
    total_gt        = 0

    image_ids = sorted(image_info.keys())
    n = len(image_ids)

    print(f"\nRunning inference on {n} images...\n")

    for i, img_id in enumerate(image_ids):
        info      = image_info[img_id]
        img_path  = os.path.join(dataset_dir, info["file_name"])

        if not os.path.exists(img_path):
            continue

        gts = gt_boxes.get(img_id, [])
        total_gt += len(gts)

        # Run model
        results = model(img_path, classes=[yolo_class],
                        conf=conf_thresh, verbose=False)

        preds = []  # [[x1,y1,x2,y2, conf], ...]
        if results and results[0].boxes is not None:
            for box_data in results[0].boxes:
                conf = float(box_data.conf.cpu())
                xyxy = box_data.xyxy.cpu().numpy()[0].tolist()
                preds.append(xyxy + [conf])

        # Sort predictions by confidence (descending)
        preds = sorted(preds, key=lambda x: x[4], reverse=True)

        matched_gts = set()
        for pred in preds:
            pred_box = pred[:4]
            conf     = pred[4]
            is_tp    = False

            for gi, gt in enumerate(gts):
                if gi in matched_gts:
                    continue
                if iou(pred_box, gt) >= iou_thresh:
                    is_tp = True
                    matched_gts.add(gi)
                    break

            all_predictions.append((img_id, conf, is_tp))

        if (i + 1) % 25 == 0 or (i + 1) == n:
            print(f"  [{i+1}/{n}] processed — running TP/FP count...")

    # ── Sort all predictions globally by confidence ──
    all_predictions.sort(key=lambda x: x[1], reverse=True)

    # ── Precision / Recall curve ──
    tp_cumsum = 0
    fp_cumsum = 0
    precisions = []
    recalls    = []

    for _, conf, is_tp in all_predictions:
        if is_tp:
            tp_cumsum += 1
        else:
            fp_cumsum += 1

        p = tp_cumsum / (tp_cumsum + fp_cumsum)
        r = tp_cumsum / total_gt if total_gt > 0 else 0.0
        precisions.append(p)
        recalls.append(r)

    tp_total = sum(1 for _, _, is_tp in all_predictions if is_tp)
    fp_total = sum(1 for _, _, is_tp in all_predictions if not is_tp)
    fn_total = total_gt - tp_total

    final_precision = tp_total / (tp_total + fp_total) if (tp_total + fp_total) > 0 else 0.0
    final_recall    = tp_total / total_gt if total_gt > 0 else 0.0
    f1              = (2 * final_precision * final_recall /
                       (final_precision + final_recall)
                       if (final_precision + final_recall) > 0 else 0.0)
    ap50            = compute_ap(recalls, precisions)

    return {
        "total_images"  : n,
        "total_gt_boxes": total_gt,
        "total_preds"   : len(all_predictions),
        "TP"            : tp_total,
        "FP"            : fp_total,
        "FN"            : fn_total,
        "Precision"     : final_precision,
        "Recall"        : final_recall,
        "F1"            : f1,
        "mAP@0.5"       : ap50,
    }


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────
def main():
    print("=" * 60)
    print("  Dog Detection Accuracy Evaluation")
    print(f"  Model   : {MODEL_PATH}")
    print(f"  Dataset : {DATASET_DIR}")
    print(f"  Conf    : {CONF_THRESH}  |  IoU@{IOU_THRESH}")
    print("=" * 60)

    model = YOLO(MODEL_PATH)

    image_info, gt_boxes = load_coco(ANNOT_FILE, COCO_DOG_CAT_ID)
    print(f"\nLoaded {len(image_info)} images with ground-truth dog boxes.")

    metrics = evaluate(
        model, image_info, gt_boxes,
        DATASET_DIR, CONF_THRESH, IOU_THRESH, YOLO_DOG_CLASS
    )

    report = [
        "",
        "=" * 60,
        "  ACCURACY REPORT  —  YOLOv11m on Detection-Dogs Dataset",
        "=" * 60,
        f"  Images evaluated        : {metrics['total_images']}",
        f"  Ground-truth dog boxes  : {metrics['total_gt_boxes']}",
        f"  Total predictions made  : {metrics['total_preds']}",
        "-" * 60,
        f"  True Positives  (TP)    : {metrics['TP']}",
        f"  False Positives (FP)    : {metrics['FP']}",
        f"  False Negatives (FN)    : {metrics['FN']}",
        "-" * 60,
        f"  Precision               : {metrics['Precision']*100:.2f}%",
        f"  Recall                  : {metrics['Recall']*100:.2f}%",
        f"  F1 Score                : {metrics['F1']*100:.2f}%",
        f"  mAP @ IoU=0.50          : {metrics['mAP@0.5']*100:.2f}%",
        "=" * 60,
    ]

    for line in report:
        print(line)

    # Save report
    out_path = os.path.join(DATASET_DIR, "eval_report.txt")
    with open(out_path, "w") as f:
        f.write("\n".join(report))
    print(f"\n  Report saved to: {out_path}\n")


if __name__ == "__main__":
    main()
