# 🛡️ ZaiGuard — Integrated AI Surveillance & Alert System

Welcome to the unified repository for **ZaiGuard**, an intelligent, multi-layer AI-powered surveillance and event filtering system.

This repository integrates four core components:
1. **Zaiguard-Prototype**: Edge video ingestion (RTSP / USB webcams / files), deep learning object detection (**YOLO26s / YOLO11s ONNX**), multi-target tracking (**ByteTrack**), local behavioral classifiers (**Unauthorized Access** and **Canine Threat / Overlap Detector**), deduplication, and OpenCV live preview HUD.
2. **FL-Project**: Scalable, cross-device Federated Learning system using **Flower (`flwr`)** and **PyTorch**, supporting multi-laptop coordinator-client network, local dataset ingestion, and a non-IID edge mimicry engine.
3. **ZAIgaurd-alert-engine**: High-performance FastAPI-based middleware service that implements a 5-layer filtering pipeline: sensitivity threshold gating, metadata enrichment, in-memory rate-limiting (**Redis**), exact rule matching (**PostgreSQL**), semantic vector suppression (**Qdrant**), and priority tiering with background outbox workers.
4. **dog-threat-detector-main**: Canine behavioral tracking subsystem containing fine-tuned model checkpoints (YOLO26s, YOLO11s), dataset preparation scripts, multi-model evaluation benchmarks, and standalone behavioral analysis.

---

## 🏗️ System Architecture & Integration Flow

```
[ IP Camera / RTSP Feed ]
          │
          ▼
┌──────────────────────────────────────────────┐
│  Zaiguard-Prototype (Edge Node)              │
│  • Reads camera stream (cv2.VideoCapture)    │
│  • Runs YOLOv8 object detector               │
│  • Tracks people (ByteTrack)                 │
│  • unauth_access Classifier (Time schedule)  │
│  • Deduplicator (Burst suppression)          │
└──────────────────────┬───────────────────────┘
                       │
                       │ Confirmed Alert Candidate
                       │ (non-blocking background thread)
                       ▼
┌──────────────────────────────────────────────┐
│  ZaiGuard Alert Engine (FastAPI Service)     │
│  • Layer 1: Sensitivity Gate (time/zone)     │
│  • Layer 2: Metadata Enrichment              │
│  • Layer 3: Redis Deduplication & Escalation  │
│  • Layer 4A: Exact Rule Suppression (Postgres)│
│  • Layer 4B: Semantic Suppression (Qdrant)   │
│  • Layer 5: Alert Tiering & Dispatch         │
└──────────────────────┬───────────────────────┘
                       │
                       ├─────────────────────────┐
                       ▼                         ▼
            ┌─────────────────────┐   ┌─────────────────────┐
            │ PostgreSQL          │   │ Qdrant Vector DB    │
            │ (alert_log          │   │ (dismissed_alerts   │
            │ hypertable)         │   │ embeddings index)   │
            └─────────────────────┘   └─────────────────────┘
```

---

## 📁 Repository Structure

```
newMix/
├── Zaiguard-Prototype/       # Edge vision pipeline & classifiers
│   ├── classifiers/          # unauth_access.py, dog_threat.py
│   ├── config/               # cameras.yaml, thresholds.yaml, schedules.yaml
│   ├── federated/            # fl_bridge.py (live feature buffer & hot-reload)
│   ├── inference/            # backbone.py (YOLO ONNX + ByteTrack)
│   ├── ingestion/            # rtsp_reader.py, frame_sampler.py
│   ├── models/onnx/          # yolo26s.onnx, yolo11s.onnx
│   ├── postproc/             # preview.py, deduplicator.py, alerter.py
│   └── tests/                # Automated unit and integration tests
├── FL-Project/               # Scalable cross-device Federated Learning hub
│   ├── src/fl/               # models.py, dataset.py, mimic.py, fl_client.py, fl_server.py
│   ├── configs/              # fl_config.yaml
│   ├── run_fl_server.py      # Coordinator launch script with LAN IP discovery
│   ├── run_fl_client.py      # Edge client node launch script
│   ├── export_laptop_package.py # Standalone zip bundler for Laptop 2
│   └── tests/                # Unit and multi-process simulation tests
├── ZAIgaurd-alert-engine/    # 5-layer FastAPI middleware
│   ├── config/               # database.py, settings.py, logging.py
│   ├── feedback/             # handler.py (operator confirm/dismiss active learning)
│   ├── layers/               # threshold_gate, enrichment, suppression, tiering
│   ├── models/               # schemas & DB models
│   └── tests/                # Unit & integration tests
├── dog-threat-detector-main/ # Dog threat benchmarks, datasets & weights
│   ├── yolo26s.pt / .onnx   # Fine-tuned detection weights
│   ├── yolo11s.pt / .onnx   # Fine-tuned detection weights
│   └── model_comparison_report_v2.txt # Benchmark reports
├── zaiguard_system_dfd_diagrams.drawio # Draw.io DFD system diagrams
└── README.md                 # Master documentation
```

---

## 📌 Project Integration Status

| Component | Status | Details |
|---|---|---|
| **Multi-Camera Ingestion** | ✅ Complete | RTSP, USB webcam, HTTP stream, or video loop with automated fallback chain. |
| **YOLO26s & YOLO11s ONNX Backbone** | ✅ Complete | High-accuracy detection for persons and dogs with CUDA GPU / CPU fallback. |
| **Animal Class Normalization** | ✅ Complete | Maps quadruped classes (cat, cow, horse, sheep) to dog so street dogs are never missed. |
| **ByteTrack Tracking** | ✅ Complete | Tracks people and dogs with persistent track IDs across frames. |
| **Unauthorized Access Classifier** | ✅ Complete | Validates camera violations based on schedules in `config/schedules.yaml`. |
| **Dog Threat & Overlap Classifier** | ✅ Complete | Real-time acceleration surge (>10 px/frame²), thrashing variance (>0.03), and 35px proximity risk scoring (0-100). |
| **Cross-Device Federated Learning** | ✅ Complete | Flower FedAvg multi-laptop network, local dataset ingestion, and non-IID edge mimicry engine. |
| **Edge Deduplication** | ✅ Complete | Local confidence and camera cooldown gates suppress burst alarms. |
| **5-Layer Central Middleware** | ✅ Complete | Full funnel (Sensitivity, Enrichment, Redis Dedup, PostgreSQL/Qdrant suppression, Tiering). |
| **Live OpenCV Preview HUD** | ✅ Complete | Real-time `PERSONS: X  DOGS: Y` counter, multi-color bounding boxes, and dynamic Risk Scores. |
| **Automated Test Coverage** | ✅ Complete | **44/44** Prototype + **51/51** Alert Engine + **6/6** FL tests passing (100%). |

---

## ⚙️ Quick Start Setup

### Step 1: Clone the Repository & Configure Subprojects

Ensure you have **Python 3.10 to 3.12**, **uv** (for Python package management), and **Docker Desktop** installed.

#### Configure the Alert Engine (`ZAIgaurd-alert-engine`)
1. Open a terminal and navigate to the alert engine folder:
   ```bash
   cd ZAIgaurd-alert-engine
   ```
2. Set up the virtual environment:
   ```bash
   python -m venv z_env
   z_env\Scripts\activate
   pip install -r requirements.txt
   ```
3. Copy the environment file template:
   ```bash
   copy .env.example .env
   ```

#### Configure the Prototype (`Zaiguard-Prototype`)
1. Open a second terminal and navigate to the prototype folder:
   ```bash
   cd Zaiguard-Prototype
   ```
2. Synchronize dependencies using `uv`:
   ```bash
   uv sync
   ```

### Step 4: Start Cross-Device Federated Learning

**On Laptop 1 (Host / Coordinator):**
```powershell
cd FL-Project
.\.venv\Scripts\activate
python run_fl_server.py --rounds 5 --min-clients 2
```

In a separate terminal on Laptop 1:
```powershell
python run_fl_client.py --server 127.0.0.1:8080 --client-id laptop-01
```

**On Laptop 2 (Client Node):**
Run `python export_laptop_package.py` on Laptop 1 to generate `zaiguard_fl_client_node.zip`. Copy to Laptop 2, extract, and connect:
```powershell
python run_fl_client.py --server <LAPTOP_1_IP>:8080 --client-id laptop-02
```

---

## 🚀 Running the Integrated System

### 1. Start Database and Caching Infrastructure
In the `ZAIgaurd-alert-engine` folder:
```bash
docker compose up -d
```
*This starts PostgreSQL, Redis, and Qdrant containers.*

### 2. Start the Alert Engine REST API
Within the `ZAIgaurd-alert-engine` folder (ensure the virtual environment `z_env` is active):
```bash
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```
*Access the Swagger API documentation at: http://localhost:8000/docs.*

### 3. Start the Video Analytics Pipeline
In the `Zaiguard-Prototype` folder:
```bash
uv run main.py
```
*This launches the multi-camera pipeline, opens a live preview window, and starts detecting/tracking violations and pushing alert events to the central API.*

---

## 🧪 Verification & Testing

### Test Suite: Alert Engine
To verify the central 5-layer pipeline:
```bash
cd ZAIgaurd-alert-engine
z_env\Scripts\pytest tests/
```

### Test Suite: Prototype
To verify edge analytics and client dispatch:
```bash
cd Zaiguard-Prototype
uv run pytest tests/
```

---

## 📂 Repository Documentation Guide
* **[INTEGRATION_GUIDE.md](file:///c:/Users/saxen/Desktop/work/capstone/newMix/INTEGRATION_GUIDE.md)**: Deep dive into the integration protocol, schema versioning, and client configuration.
* **[Zaiguard-Prototype/remainingShikhar.md](file:///c:/Users/saxen/Desktop/work/capstone/newMix/Zaiguard-Prototype/remainingShikhar.md)**: Task list tracker detailing completed items and future tasks.
* **[Zaiguard-Prototype/FUTURE_IMPLEMENTATION_GUIDE.md](file:///c:/Users/saxen/Desktop/work/capstone/newMix/Zaiguard-Prototype/FUTURE_IMPLEMENTATION_GUIDE.md)**: Architectural guide for upcoming features (dashboard, storage adapters, federated learning).
