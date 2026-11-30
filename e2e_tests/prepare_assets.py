"""
e2e_tests/prepare_assets.py

Creates the test assets the live stages need (they are not in the repo:
weights and videos are gitignored). Everything goes to e2e_tests/assets/,
nothing is written into the project folders.

  yolo26s.pt / yolo26s.onnx   stock COCO YOLO26s (same family as the project's
  yolo11s.pt / yolo11s.onnx   fine-tuned models) exported with the project's
                              own settings (tools/export_onnx.py: opset 17, 640)
  scene_person_dog.mp4        real people (ultralytics bus.jpg) + a real dog
                              photo that walks, then lunges into a person

Run with the Zaiguard-Prototype venv:  python e2e_tests/prepare_assets.py
Idempotent: existing assets are kept.
"""

from __future__ import annotations

import json
import shutil
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import ultralytics
from ultralytics import YOLO

ASSETS = Path(__file__).resolve().parent / "assets"
DOG_URL = ("https://upload.wikimedia.org/wikipedia/commons/2/26/"
           "YellowLabradorLooking_new.jpg")
W, H, FPS = 1280, 720, 25


def export(model_name: str) -> dict:
    pt, onnx = ASSETS / f"{model_name}.pt", ASSETS / f"{model_name}.onnx"
    if not pt.exists():
        YOLO(f"{model_name}.pt")                     # downloads to CWD
        shutil.move(f"{model_name}.pt", pt)
    if not onnx.exists():
        out = YOLO(str(pt)).export(format="onnx", imgsz=640, opset=17,
                                   dynamic=False, simplify=True, half=False)
        Path(out).replace(onnx)
    import onnxruntime as ort
    sess = ort.InferenceSession(str(onnx), providers=["CPUExecutionProvider"])
    return {"onnx": str(onnx), "outputs": [list(o.shape) for o in sess.get_outputs()]}


def dog_image() -> np.ndarray:
    p = ASSETS / "dog.jpg"
    if not p.exists():
        req = urllib.request.Request(DOG_URL, headers={"User-Agent": "zaiguard-e2e-tests/1.0"})
        p.write_bytes(urllib.request.urlopen(req, timeout=60).read())
    img = cv2.imread(str(p))
    # crop to the dog (the photo is mostly dog) and scale to ~260 px wide
    h, w = img.shape[:2]
    crop = img[int(h * 0.05): int(h * 0.98), int(w * 0.08): int(w * 0.92)]
    s = 260 / crop.shape[1]
    return cv2.resize(crop, (260, int(crop.shape[0] * s)))


def background() -> np.ndarray:
    bus = cv2.imread(str(Path(ultralytics.__file__).parent / "assets" / "bus.jpg"))
    bh, bw = bus.shape[:2]
    s = H / bh
    bus = cv2.resize(bus, (int(bw * s), H))
    bg = np.full((H, W, 3), (95, 105, 100), np.uint8)
    bg[:, W - bus.shape[1]:] = bus
    return bg


def make_video(model_pt: Path) -> dict:
    out = ASSETS / "scene_person_dog.mp4"
    meta_path = ASSETS / "scene_person_dog.json"
    if out.exists() and meta_path.exists():
        return json.loads(meta_path.read_text())

    bg, dog = background(), dog_image()
    dh, dw = dog.shape[:2]

    # Aim the lunge at the left-most person the model sees in the background
    res = YOLO(str(model_pt))(bg, classes=[0], verbose=False)[0]
    persons = sorted(res.boxes.xyxy.cpu().numpy().tolist(), key=lambda b: b[0])
    assert persons, "no person detected in background — cannot build scene"
    px1, py1, px2, py2 = persons[0]
    target_x = int(px1 - dw * 0.35)           # dog ends overlapping the person
    y = int(min(H - dh - 5, py2 - dh))         # dog's feet near person's feet

    xs: list[int] = []
    x = 20.0
    while len(xs) < 4 * FPS:                   # 4 s calm walk (2 px/frame)
        xs.append(int(x)); x += 2
    v = 2.0
    while x < target_x:                        # lunge: accelerating sprint
        v = min(v + 12, 60); x += v; xs.append(int(min(x, target_x)))
    xs += [target_x] * (4 * FPS)               # 4 s on top of the person

    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    for i, dx in enumerate(xs):
        frame = bg.copy()
        d = dog
        if i >= len(xs) - 4 * FPS:             # thrashing: aspect ratio swings
            f = 1.0 + (0.3 if (i // 2) % 2 else -0.25)
            d = cv2.resize(dog, (int(dw * f), dh))
        x0 = max(0, min(W - d.shape[1], dx))
        frame[y:y + d.shape[0], x0:x0 + d.shape[1]] = d
        writer.write(frame)
    writer.release()

    meta = {"video": str(out), "frames": len(xs), "fps": FPS,
            "person_box": [round(v) for v in persons[0]], "dog_final_x": target_x}
    meta_path.write_text(json.dumps(meta, indent=2))
    return meta


def main() -> None:
    ASSETS.mkdir(exist_ok=True)
    info = {"yolo26s": export("yolo26s"), "yolo11s": export("yolo11s")}
    info["video"] = make_video(ASSETS / "yolo11s.pt")
    (ASSETS / "assets.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
