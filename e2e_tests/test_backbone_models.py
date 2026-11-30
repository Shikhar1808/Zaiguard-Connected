"""
e2e_tests/test_backbone_models.py — Stage 6a: detection backbone vs real models.

Runs the prototype's real ONNX backbone code (inference/backbone.py) on a real
image with both model families the project uses (YOLO26s, YOLO11s) and checks
its detections against Ultralytics' own reference predictions.

Runs in the Zaiguard-Prototype venv. Needs e2e_tests/prepare_assets.py first.
"""

from __future__ import annotations

import threading
from pathlib import Path

import numpy as np
import pytest
import ultralytics
from ultralytics import YOLO

from _env import E2E_DIR, PROTO_DIR, add_to_path

add_to_path(PROTO_DIR)

import cv2  # noqa: E402

from core.config_loader import ThresholdConfig  # noqa: E402
from inference.backbone import BackboneInference, _build_session  # noqa: E402

ASSETS = E2E_DIR / "assets"
BUS = Path(ultralytics.__file__).parent / "assets" / "bus.jpg"


def iou(a, b) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / area if area else 0.0


def reference_persons(model: str, frame: np.ndarray) -> list[list[float]]:
    r = YOLO(str(ASSETS / f"{model}.pt"))(frame, classes=[0], conf=0.30, verbose=False)[0]
    return r.boxes.xyxy.cpu().numpy().tolist()


def backbone_detections(model: str, frame: np.ndarray):
    onnx = ASSETS / f"{model}.onnx"
    if not onnx.exists():
        pytest.skip(f"{onnx} missing — run e2e_tests/prepare_assets.py")
    cfg = ThresholdConfig(backbone_model=str(onnx))
    bb = BackboneInference(None, None, cfg, threading.Event())
    bb._session = _build_session(str(onnx))
    assert bb._session is not None, "backbone fell back to PASSTHROUGH"
    return bb._run_model(frame)


@pytest.mark.parametrize("model", ["yolo11s", "yolo26s"])
def test_backbone_detects_people_like_reference(model):
    frame = cv2.imread(str(BUS))
    ref = reference_persons(model, frame)
    assert len(ref) >= 3, "reference model found too few people in bus.jpg"

    boxes, scores, labels = backbone_detections(model, frame)
    persons = [b for b, l in zip(boxes.tolist(), labels.tolist()) if l == 0]

    matched = sum(any(iou(r, p) >= 0.5 for p in persons) for r in ref)
    assert matched >= len(ref) - 1, (
        f"{model}: backbone matched {matched}/{len(ref)} reference people; "
        f"backbone returned {len(boxes)} boxes, labels={sorted(set(labels.tolist()))}, "
        f"first boxes={np.round(boxes[:3]).tolist()}"
    )
    assert all(0 <= s <= 1 for s in scores)


@pytest.mark.parametrize("model", ["yolo11s", "yolo26s"])
def test_backbone_detects_dog_as_dog_class(model):
    dog = cv2.imread(str(ASSETS / "dog.jpg"))
    if dog is None:
        pytest.skip("dog.jpg missing — run e2e_tests/prepare_assets.py")
    boxes, scores, labels = backbone_detections(model, dog)
    assert 16 in labels.tolist(), f"{model}: no dog (class 16) detected; labels={labels.tolist()}"
