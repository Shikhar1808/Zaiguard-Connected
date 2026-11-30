# Real-Time Canine Threat & Overlap Detection (ZaiGuard Integration)

This project implements a robust bounding box kinematic tracking system to identify aggressive dog behaviors and alert users to potential human-canine conflicts. It combines an optimized YOLO11s / YOLO26s detector with mathematical heuristics to detect sudden acceleration (lunging), rapid aspect-ratio variance (thrashing), and dangerous spatial proximity / overlaps.

---

## Key Features

### 1. Multi-Subject Tracking & Animal Class Normalization
* Actively tracks both `person` and `dog` classes using persistent IDs (`ByteTrack`).
* Handles COCO quadruped fallbacks (`cat`, `cow`, `horse`, `sheep` $\rightarrow$ `dog`) to ensure street dogs and pariah dogs with diverse builds are accurately captured.

### 2. Kinematic Behavior Analysis
* **Acceleration / Lunging**: Detects sudden acceleration surges exceeding `10.0 px/frame²`.
* **Thrashing / Violent Shaking**: Detects rapid bounding box aspect-ratio variance exceeding `0.03`.

### 3. Spatial Proximity & Dynamic Risk Scoring (0–100)
* Evaluates both direct bounding box intersection and a **35px proximity boundary**.
* Visual Status:
  * 🔴 **Red (`ALERT: ATTACK / LUNGE`)**: Aggressive lunge / thrashing near a person with `RISK SCORE: XX/100`.
  * 🟠 **Orange (`PROXIMITY`)**: Close interaction under safe / low movement.
  * 🟢 **Green (`Safe`)**: Normal isolated movement.

### 4. ZaiGuard Alert Engine Direct Webhook Dispatch
* Direct integration with `ZAIgaurd-alert-engine` via `--alert-engine http://localhost:8000/events`.

---

## How to Run

### Standalone Inference
```bash
python detect_threat.py path/to/video.mp4 --model yolo11s.pt --show-gui
```

### Standalone Inference with Live Alert Engine Dispatch
```bash
python detect_threat.py path/to/video.mp4 --model yolo11s.pt --alert-engine http://localhost:8000/events --show-gui
```

### Run via Docker
```bash
docker-compose run --rm trainer python detect_threat.py your_video.mp4
```

---

## Exported Edge ONNX Models
* `yolo11s.onnx` — High accuracy ONNX export for edge CPUs & TensorRT.
* `yolo26s.onnx` — Fine-tuned ONNX export.
