# 🛡️ ZaiGuard — Integrated AI Surveillance & Alert System

Welcome to the unified repository for **ZaiGuard**, an intelligent, multi-layer AI-powered surveillance, event detection, and middleware filtering system.

This repository integrates three core components:
1. **Zaiguard-Prototype**: Edge video ingestion (RTSP / USB webcams / files), deep learning object detection (**YOLO11s / YOLOv8 ONNX**), multi-target tracking (**ByteTrack**), local behavioral classifiers (**Unauthorized Access** and **Canine Threat / Overlap Detector**), deduplication, and OpenCV live preview HUD.
2. **ZAIgaurd-alert-engine**: High-performance FastAPI-based middleware service that implements a 5-layer filtering pipeline: sensitivity threshold gating, metadata enrichment, in-memory rate-limiting (**Redis**), exact rule matching (**PostgreSQL**), semantic vector suppression (**Qdrant**), and priority tiering with background outbox workers.
3. **dog-threat-detector-main**: Canine behavioral tracking subsystem containing fine-tuned model checkpoints (YOLO11s, YOLO26s), dataset preparation scripts, multi-model evaluation benchmarks, and standalone CLI threat detection.

---

## 🏗️ System Architecture & Data Flow

```
[ Camera Stream / Video Feed ]
              │
              ▼
┌──────────────────────────────────────────────────────────┐
│  Zaiguard-Prototype (Edge Vision Node)                   │
│  • Reads camera stream (cv2.VideoCapture)                │
│  • Runs YOLO11s / YOLOv8 ONNX (Person & Dog detection)   │
│  • Multi-target tracking (ByteTrack persistent IDs)      │
│  • Classifiers:                                          │
│    ├─► unauth_access (Access schedule time window)       │
│    └─► dog_attack    (Kinematic lunge & overlap monitor) │
│  • Deduplicator (Confidence + cooldown gating)           │
│  • Live OpenCV Preview HUD with dynamic Risk Scores      │
└────────────────────────────┬─────────────────────────────┘
                             │ Confirmed Alert Candidate
                             │ (non-blocking HTTP POST)
                             ▼
┌──────────────────────────────────────────────────────────┐
│  ZAIgaurd-alert-engine (FastAPI Middleware Service)      │
│  • Layer 1: Sensitivity Threshold Gate (time/zone rules) │
│  • Layer 2: Metadata & Description Enrichment            │
│  • Layer 3: Redis Deduplication & Confidence Escalation  │
│  • Layer 4A: Exact Rule Suppression (PostgreSQL)         │
│  • Layer 4B: Semantic Suppression (Qdrant Vector DB)     │
│  • Layer 5: Alert Priority Tiering (CRITICAL/HIGH/MEDIUM)│
│  • Outbox Background Worker (Async event publishing)     │
└────────────────────────────┬─────────────────────────────┘
                             │
                             ├──────────────────────────┐
                             ▼                          ▼
                  ┌──────────────────────┐   ┌──────────────────────┐
                  │ PostgreSQL (Port 5433│   │ Qdrant (Port 6333)   │
                  │ (alerts & outbox)    │   │ (semantic vectors)   │
                  └──────────────────────┘   └──────────────────────┘
```

---

## 📌 Feature Matrix

| Feature | Status | Details |
|---|---|---|
| **Multi-Camera Ingestion** | ✅ Complete | RTSP, USB webcam, HTTP stream, or video loop with automated fallback chain. |
| **YOLO11s ONNX Backbone** | ✅ Complete | High-accuracy detection for persons and dogs with CUDA GPU / CPU fallback. |
| **Animal Class Normalization** | ✅ Complete | Maps quadruped classes (cat, cow, horse, sheep) to dog so street dogs are never missed. |
| **ByteTrack Tracking** | ✅ Complete | Tracks people and dogs with persistent track IDs across frames. |
| **Unauthorized Access Classifier** | ✅ Complete | Validates camera violations based on schedules in `config/schedules.yaml`. |
| **Dog Threat & Overlap Classifier** | ✅ Complete | Real-time acceleration surge (>8 px/frame²), thrashing variance (>0.03), and 35px proximity risk scoring (0-100). |
| **Edge Deduplication** | ✅ Complete | Local confidence and camera cooldown gates suppress burst alarms. |
| **5-Layer Central Middleware** | ✅ Complete | Full funnel (Sensitivity, Enrichment, Redis Dedup, PostgreSQL/Qdrant suppression, Tiering). |
| **Live OpenCV Preview HUD** | ✅ Complete | Real-time `PERSONS: X  DOGS: Y` counter, multi-color bounding boxes, and dynamic Risk Scores. |
| **Automated Test Coverage** | ✅ Complete | **44/44** Prototype tests + **51/51** Alert Engine tests passing (100%). |

---

## ⚙️ Quick Start Setup

### Step 1: Start Infrastructure Containers (Docker)
In `ZAIgaurd-alert-engine`:
```powershell
cd ZAIgaurd-alert-engine
docker compose up -d
```
*Port mappings:* PostgreSQL on `5433`, Redis on `6381`, Qdrant on `6333`.

### Step 2: Start the Alert Engine Backend
```powershell
cd ZAIgaurd-alert-engine
.\z_env\Scripts\activate
uvicorn main:app --host 0.0.0.0 --port 8000
```

### Step 3: Start the Edge Prototype
In a separate terminal:
```powershell
cd Zaiguard-Prototype
.\.venv\Scripts\activate
python main.py
```
*(Use `python main.py --no-preview` if running headless without GUI).*

---

## 📁 Repository Structure

```
newMix/
├── Zaiguard-Prototype/       # Edge vision pipeline & classifiers
│   ├── classifiers/          # unauth_access.py, dog_threat.py
│   ├── config/               # cameras.yaml, thresholds.yaml, schedules.yaml
│   ├── inference/            # backbone.py (YOLO ONNX + ByteTrack)
│   ├── ingestion/            # rtsp_reader.py, frame_sampler.py
│   ├── postproc/             # preview.py, deduplicator.py, alerter.py
│   └── tests/                # 44 automated unit tests
├── ZAIgaurd-alert-engine/    # 5-layer FastAPI middleware
│   ├── config/               # database.py, settings.py, logging.py
│   ├── layers/               # threshold_gate, enrichment, suppression, tiering
│   ├── models/               # schemas & DB models
│   └── tests/                # 51 unit & integration tests
├── dog-threat-detector-main/ # Dog threat standalone scripts, models & benchmarks
│   ├── detect_threat.py      # Standalone threat detector CLI
│   ├── yolo11s.pt / .onnx   # Fine-tuned detection weights
│   └── yolo26s.pt / .onnx   # Fine-tuned detection weights
├── zaiguard_system_dfd_diagrams.drawio # 4-page Draw.io DFD system diagrams
└── README.md                 # Master documentation
```
