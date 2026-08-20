"""
train_all_models.py  (v2 — Merged Dataset + Two-Phase Training + YOLO26m)
--------------------------------------------------------------------------
Fine-tunes 5 models on the merged dog detection dataset using two-phase training:
  Phase 1: Freeze backbone (first 10 layers), train detection head only — fast convergence
  Phase 2: Unfreeze all, fine-tune end-to-end at lower LR — maximum accuracy

Models: yolo11n, yolo11s, yolo11m, yolo11l, yolo26m

Run inside Docker:
    docker-compose run --rm trainer python train_all_models.py
"""

import shutil
import torch
from pathlib import Path
from ultralytics import YOLO

# ─── Config ───────────────────────────────────────────────────────────────────
DATASET_YAML = "/app/datasets/merged-dogs/merged-dogs.yaml"

PHASE1_EPOCHS   = 20       # freeze backbone
PHASE2_EPOCHS   = 50       # full fine-tune
PATIENCE        = 15
IMG_SIZE        = 640
WORKERS         = 2        # safe for Docker shared memory

# (weights, run_name, phase1_batch, phase2_batch)
MODELS = [
    ("yolo26s.pt",  "merged-yolo26s", 16, 16),
]

DEVICE = 0 if torch.cuda.is_available() else "cpu"
# ──────────────────────────────────────────────────────────────────────────────


def train_phase(weights_or_path, run_name, phase, epochs, batch, freeze=None):
    """Run one training phase. Returns path to best.pt."""
    label = f"Phase {phase} ({'frozen backbone' if freeze else 'full fine-tune'})"
    print(f"\n  ── {label} ──  epochs={epochs}  batch={batch}  freeze={freeze}")

    model = YOLO(weights_or_path)

    kwargs = dict(
        data          = DATASET_YAML,
        epochs        = epochs,
        imgsz         = IMG_SIZE,
        batch         = batch,
        patience      = PATIENCE,
        device        = DEVICE,
        workers       = WORKERS,
        name          = f"{run_name}-ph{phase}",
        project       = "/app/runs/detect",
        exist_ok      = True,
        verbose       = True,
        # Optimizer settings
        optimizer     = "AdamW",
        lr0           = 0.001 if phase == 1 else 0.0005,
        lrf           = 0.01,
        momentum      = 0.937,
        weight_decay  = 0.0005,
        warmup_epochs = 3,
        cos_lr        = True,
        # Augmentation
        hsv_h=0.015, hsv_s=0.7, hsv_v=0.4,
        flipud=0.0,  fliplr=0.5,
        mosaic=1.0,  mixup=0.1,
        # Aggressive CCTV Domain Augmentations
        scale=0.5,          # Simulate distant dogs
        erasing=0.4,        # Simulate occlusions
        translate=0.2,      # Random center-shifting
        degrees=10.0,       # Simulate weird camera angles
    )
    if freeze is not None:
        kwargs["freeze"] = freeze

    # Try full batch, auto-halve once on OOM
    for attempt_batch in [batch, max(1, batch // 2)]:
        try:
            kwargs["batch"] = attempt_batch
            model.train(**kwargs)
            break
        except RuntimeError as e:
            if "out of memory" in str(e).lower() and attempt_batch > 1:
                print(f"    [OOM] Retrying with batch={attempt_batch // 2}...")
                torch.cuda.empty_cache()
            else:
                raise

    best = Path(f"/app/runs/detect/{run_name}-ph{phase}/weights/best.pt")
    return str(best) if best.exists() else None


def train_model(base_weights, run_name, p1_batch, p2_batch):
    print(f"\n{'='*62}")
    print(f"  Model     : {base_weights}")
    print(f"  Run name  : {run_name}")
    print(f"  Device    : {'GPU — ' + torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
    print(f"{'='*62}")

    # Phase 1: Freeze first 10 layers (backbone)
    ph1_best = train_phase(base_weights, run_name, phase=1,
                            epochs=PHASE1_EPOCHS, batch=p1_batch, freeze=10)
    if not ph1_best:
        print(f"  [WARN] Phase 1 best.pt not found, falling back to base weights for Phase 2")
        ph1_best = base_weights

    # Phase 2: Full fine-tune starting from Phase 1 weights
    ph2_best = train_phase(ph1_best, run_name, phase=2,
                            epochs=PHASE2_EPOCHS, batch=p2_batch, freeze=None)

    # Copy final best.pt to a clean location
    final_dir = Path(f"/app/runs/detect/{run_name}/weights")
    final_dir.mkdir(parents=True, exist_ok=True)
    final_best = final_dir / "best.pt"

    src = ph2_best if ph2_best and Path(ph2_best).exists() else ph1_best
    if src and Path(src).exists():
        shutil.copy2(src, final_best)
        print(f"\n  ✅ Final weights: {final_best}  ({final_best.stat().st_size/1e6:.1f} MB)")
    else:
        print(f"  ⚠️  Could not locate final best.pt for {run_name}")

    return str(final_best)


def main():
    print("\n" + "="*62)
    print("  Multi-Model Two-Phase Training — Merged Dog Dataset")
    print("="*62)
    print(f"  CUDA available : {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"  GPU            : {torch.cuda.get_device_name(0)}")
        print(f"  VRAM           : {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB")

    if not Path(DATASET_YAML).exists():
        print(f"\n[ERROR] Dataset YAML not found: {DATASET_YAML}")
        print("  Run prepare_merged_dataset.py on the host first.")
        return

    # Count dataset size
    train_imgs = len(list(Path("/app/datasets/merged-dogs/images/train").glob("*.jpg")))
    val_imgs   = len(list(Path("/app/datasets/merged-dogs/images/val").glob("*.jpg")))
    print(f"  Train images   : {train_imgs}")
    print(f"  Val images     : {val_imgs}")

    # Clean stale incomplete runs
    for _, run_name, _, _ in MODELS:
        for suffix in ["-ph1", "-ph2", ""]:
            stale = Path(f"/app/runs/detect/{run_name}{suffix}")
            if stale.exists() and not (stale / "weights" / "best.pt").exists():
                print(f"  [CLEANUP] Removing incomplete run: {stale}")
                shutil.rmtree(stale, ignore_errors=True)

    completed = {}
    for base_weights, run_name, p1_batch, p2_batch in MODELS:
        try:
            best = train_model(base_weights, run_name, p1_batch, p2_batch)
            completed[run_name] = best
        except Exception as e:
            print(f"\n  [ERROR] {run_name} failed: {e}")
            completed[run_name] = "FAILED"

    print("\n" + "="*62)
    print("  ✅ All training complete!")
    print("="*62)
    for name, path in completed.items():
        status = "✅" if path != "FAILED" else "❌"
        print(f"  {status} {name:<24} → {path}")
    print("\nNext: docker-compose run --rm trainer python compare_models.py")


if __name__ == "__main__":
    main()
