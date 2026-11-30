"""
compare_models.py  (v2 — 5 Models, Merged Dataset, conf=0.5)
-------------------------------------------------------------
Evaluates all 5 fine-tuned models on the merged validation split.
Confidence threshold = 0.5 for accurate Precision scores.

Run after training:
    docker-compose run --rm trainer python compare_models.py
"""

import os
import cv2
import numpy as np
from pathlib import Path
from ultralytics import YOLO

# ─── Config ───────────────────────────────────────────────────────────────────
VAL_IMG_DIR = "/app/datasets/merged-dogs/images/val"
VAL_LBL_DIR = "/app/datasets/merged-dogs/labels/val"
CONF_THRESH = 0.50      # raised from 0.25 — reduces false positives significantly
IOU_THRESH  = 0.50
REPORT_OUT  = "/app/model_comparison_vanilla_vs_trained.txt"

MODELS = {
    "YOLO26s_Vanilla": "/app/yolo26s.pt",
    "YOLO26s_Trained": "/app/runs/detect/merged-yolo26s/weights/best.pt",
}
# ──────────────────────────────────────────────────────────────────────────────


def iou(a, b):
    xA, yA = max(a[0], b[0]), max(a[1], b[1])
    xB, yB = min(a[2], b[2]), min(a[3], b[3])
    inter  = max(0, xB-xA) * max(0, yB-yA)
    union  = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter / union if union > 0 else 0.0


def load_gt(lbl_path, w, h):
    boxes = []
    if not Path(lbl_path).exists():
        return boxes
    for line in Path(lbl_path).read_text().strip().splitlines():
        p = line.split()
        if len(p) < 5:
            continue
        cx, cy, bw, bh = float(p[1]), float(p[2]), float(p[3]), float(p[4])
        boxes.append([(cx-bw/2)*w, (cy-bh/2)*h, (cx+bw/2)*w, (cy+bh/2)*h])
    return boxes


def compute_ap(recalls, precisions):
    ap = 0.0
    for thr in np.linspace(0, 1, 11):
        p = [p for r, p in zip(recalls, precisions) if r >= thr]
        ap += max(p) if p else 0.0
    return ap / 11.0


def evaluate(name, model_path):
    print(f"\n  [{name}] Evaluating {Path(model_path).name} ...")
    model     = YOLO(model_path)
    img_files = sorted(Path(VAL_IMG_DIR).glob("*"))
    img_files = [f for f in img_files if f.suffix.lower() in {".jpg", ".jpeg", ".png"}]

    total_gt  = 0
    all_preds = []

    for img_path in img_files:
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]

        lbl   = Path(VAL_LBL_DIR) / (img_path.stem + ".txt")
        gts   = load_gt(str(lbl), w, h)
        total_gt += len(gts)

        # If it's a Vanilla model, Dog is class 16. If Trained, Dog is class 0.
        target_class = [16] if "Vanilla" in name else [0]
        results = model(str(img_path), classes=target_class, conf=CONF_THRESH, verbose=False)
        preds   = []
        if results and results[0].boxes is not None:
            for b in results[0].boxes:
                preds.append(b.xyxy.cpu().numpy()[0].tolist() + [float(b.conf.cpu())])

        preds.sort(key=lambda x: x[4], reverse=True)
        matched = set()
        for pred in preds:
            box, conf = pred[:4], pred[4]
            is_tp = False
            for gi, gt in enumerate(gts):
                if gi in matched:
                    continue
                if iou(box, gt) >= IOU_THRESH:
                    is_tp = True
                    matched.add(gi)
                    break
            all_preds.append((conf, is_tp))

    all_preds.sort(key=lambda x: x[0], reverse=True)
    tp_c, fp_c = 0, 0
    precs, recs = [], []
    for _, is_tp in all_preds:
        if is_tp: tp_c += 1
        else:     fp_c += 1
        precs.append(tp_c / (tp_c + fp_c))
        recs.append(tp_c / total_gt if total_gt > 0 else 0.0)

    tp = sum(1 for _, t in all_preds if t)
    fp = sum(1 for _, t in all_preds if not t)
    fn = total_gt - tp
    p  = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    r  = tp / total_gt  if total_gt  > 0 else 0.0
    f1 = 2*p*r/(p+r) if (p+r) > 0 else 0.0
    ap = compute_ap(recs, precs)

    result = {"name": name, "TP": tp, "FP": fp, "FN": fn,
              "P": p, "R": r, "F1": f1, "mAP": ap, "gt": total_gt}
    print(f"    → P={p*100:.1f}%  R={r*100:.1f}%  F1={f1*100:.1f}%  mAP@0.5={ap*100:.1f}%  "
          f"TP={tp}  FP={fp}  FN={fn}")
    return result


def confusion_box(m):
    tp, fp, fn = m["TP"], m["FP"], m["FN"]
    prec = m["P"] * 100
    rec  = m["R"] * 100
    return "\n".join([
        f"  ┌──────────────────────────────────────────────────┐",
        f"  │  Confusion Matrix — {m['name']:<29}│",
        f"  ├───────────────────────┬──────────┬───────────────┤",
        f"  │                       │ Pred Dog │  Pred Bkg     │",
        f"  ├───────────────────────┼──────────┼───────────────┤",
        f"  │  Actual Dog           │  TP={tp:<5} │  FN={fn:<9}│",
        f"  │  Actual Bkg           │  FP={fp:<5} │  TN= N/A     │",
        f"  ├───────────────────────┴──────────┴───────────────┤",
        f"  │  Precision: {prec:5.1f}%    Recall: {rec:5.1f}%             │",
        f"  └──────────────────────────────────────────────────┘",
    ])


def comparison_table(results):
    hdr = (f"  {'Model':<12} {'Precision':>10} {'Recall':>8} "
           f"{'F1':>8} {'mAP@0.5':>9} {'TP':>5} {'FP':>5} {'FN':>5} {'TP Rate':>8}")
    sep = "  " + "─" * (len(hdr) - 2)
    rows = [hdr, sep]
    for r in results:
        tp_rate = r["TP"] / (r["TP"] + r["FN"]) * 100 if (r["TP"] + r["FN"]) > 0 else 0
        rows.append(
            f"  {r['name']:<12} "
            f"{r['P']*100:>9.2f}% "
            f"{r['R']*100:>7.2f}% "
            f"{r['F1']*100:>7.2f}% "
            f"{r['mAP']*100:>8.2f}% "
            f"{r['TP']:>5} {r['FP']:>5} {r['FN']:>5} "
            f"{tp_rate:>7.1f}%"
        )
    return "\n".join(rows)


def best_model(results, key):
    return max(results, key=lambda r: r[key])["name"]


def main():
    print("\n" + "="*65)
    print("  Multi-Model Comparison (v2) — 5 Models, conf=0.5")
    print("="*65)

    # Check which models are available
    available = {}
    missing   = []
    for name, path in MODELS.items():
        if Path(path).exists():
            available[name] = path
        else:
            missing.append(f"  ✗ {name}: {path}")

    if missing:
        print("\n  [WARNING] Missing weights (skipping these models):")
        for m in missing: print(m)

    if not available:
        print("\n[ERROR] No trained models found. Run train_all_models.py first.")
        return

    results = []
    for name, path in available.items():
        r = evaluate(name, path)
        results.append(r)

    # ── Build report ────────────────────────────────────────────────────────
    val_count = len([f for f in Path(VAL_IMG_DIR).iterdir()
                     if f.suffix.lower() in {".jpg",".jpeg",".png"}])
    lines = [
        "=" * 70,
        "  MULTI-MODEL COMPARISON REPORT v2",
        "  YOLOv11 (n/s/m/L) + YOLO26m — Fine-Tuned on Merged Dog Dataset",
        "=" * 70,
        f"  Confidence Threshold : {CONF_THRESH}  (raised from 0.25 to cut FPs)",
        f"  IoU Threshold        : {IOU_THRESH}",
        f"  Val Images           : {val_count}",
        f"  Total GT Dog Boxes   : {results[0]['gt'] if results else 'N/A'}",
        f"  Training Strategy    : Two-Phase (backbone freeze → full fine-tune)",
        f"  Dataset              : Detection Dogs + Oxford-IIIT Pet (~2,700 images)",
        "",
        "─" * 70,
        "  CONFUSION MATRICES",
        "─" * 70,
    ]
    for r in results:
        lines.append(confusion_box(r))
        lines.append("")

    lines += [
        "─" * 70,
        "  METRIC COMPARISON TABLE",
        "─" * 70,
        comparison_table(results),
        "",
        "─" * 70,
        "  ANALYSIS",
        "─" * 70,
        f"  Best Precision  : {best_model(results, 'P')}",
        f"  Best Recall     : {best_model(results, 'R')}",
        f"  Best F1 Score   : {best_model(results, 'F1')}",
        f"  Best mAP@0.5    : {best_model(results, 'mAP')}",
        "",
        "  Training Details:",
        "  - Phase 1: 20 epochs, freeze=10 (backbone frozen), LR=0.001",
        "    Trains only the detection head for rapid initial convergence.",
        "  - Phase 2: 50 epochs, all layers unfrozen, LR=0.0005",
        "    Full end-to-end fine-tune for maximum accuracy.",
        "  - Dataset: Detection Dogs (Roboflow) + Oxford-IIIT Pet (dog class only)",
        "  - Augmentation: Mosaic, MixUp, HSV jitter, horizontal flip",
        "  - Hardware: RTX 3050 6GB Laptop GPU via Docker (NVIDIA PyTorch 24.01)",
        "=" * 70,
    ]

    report = "\n".join(lines)
    print("\n\n" + report)
    Path(REPORT_OUT).write_text(report)
    print(f"\n  Report saved to: {REPORT_OUT}")


if __name__ == "__main__":
    main()
