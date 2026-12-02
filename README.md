# 🛡️ ZaiGuard — Integrated AI Surveillance & Alert System

Welcome to the unified repository for **ZaiGuard**, an intelligent, multi-layer AI-powered surveillance, event detection, and middleware filtering system.

This repository integrates four core components:
1. **Zaiguard-Prototype**: Edge video ingestion (RTSP / USB webcams / files), deep learning object detection (**YOLO26s / YOLO11s ONNX**), multi-target tracking (**ByteTrack**), local behavioral classifiers (**Unauthorized Access** and **Canine Threat / Overlap Detector**), deduplication, and OpenCV live preview HUD.
2. **FL-Project**: Scalable, cross-device Federated Learning system using **Flower (`flwr`)** and **PyTorch**, supporting multi-laptop coordinator-client network, local dataset ingestion, and a non-IID edge mimicry engine.
3. **ZAIgaurd-alert-engine**: High-performance FastAPI-based middleware service that implements a 5-layer filtering pipeline: sensitivity threshold gating, metadata enrichment, in-memory rate-limiting (**Redis**), exact rule matching (**PostgreSQL**), semantic vector suppression (**Qdrant**), and priority tiering with background outbox workers.
4. **dog-threat-detector-main**: Canine behavioral tracking subsystem containing fine-tuned model checkpoints (YOLO26s, YOLO11s), dataset preparation scripts, multi-model evaluation benchmarks, and standalone behavioral analysis.

---

## 🏗️ System Architecture & Data Flow

```
[ Camera Stream / Video Feed ]
              │
              ▼
┌──────────────────────────────────────────────────────────┐
│  Zaiguard-Prototype (Edge Vision Node)                   │
│  • Reads camera stream (cv2.VideoCapture)                │
│  • Runs YOLO26s / YOLO11s ONNX (Person & Dog detection)  │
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
                  │ PostgreSQL (Port 5433│   │ Qdrant (Port 6335)   │
                  │ (alerts & outbox)    │   │ (semantic vectors)   │
                  └──────────────────────┘   └──────────────────────┘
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
│   └── tests/                # 44 automated unit tests
├── FL-Project/               # Scalable cross-device Federated Learning hub
│   ├── src/fl/               # models.py, dataset.py, mimic.py, fl_client.py, fl_server.py
│   ├── configs/              # fl_config.yaml
│   ├── run_fl_server.py      # Coordinator launch script with LAN IP discovery
│   ├── run_fl_client.py      # Edge client node launch script
│   ├── export_laptop_package.py # Standalone zip bundler for Laptop 2
│   └── tests/                # 6 unit and multi-process simulation tests
├── ZAIgaurd-alert-engine/    # 5-layer FastAPI middleware
│   ├── config/               # database.py, settings.py, logging.py
│   ├── feedback/             # handler.py (operator confirm/dismiss active learning)
│   ├── layers/               # threshold_gate, enrichment, suppression, tiering
│   ├── models/               # schemas & DB models
│   └── tests/                # 51 unit & integration tests
├── dashboard-backend/        # FastAPI API for the dashboard (auth, analytics, live WebSocket)
├── dashboard-frontend/       # Next.js operator dashboard (light + dark, Playwright/Vitest tests)
├── e2e_tests/                # Cross-module end-to-end tests (run_all_tests.py)
├── docs/ADDING_A_PIPELINE.md # How to switch on violence / road-accident detection
├── dog-threat-detector-main/ # Dog threat benchmarks, datasets & weights
│   ├── yolo26s.pt / .onnx   # Fine-tuned detection weights
│   ├── yolo11s.pt / .onnx   # Fine-tuned detection weights
│   └── model_comparison_report_v2.txt # Benchmark reports
├── zaiguard_system_dfd_diagrams.drawio # 4-page Draw.io DFD system diagrams
└── README.md                 # Master documentation
```

---

## 📌 Feature Matrix

| Feature | Status | Details |
|---|---|---|
| **Multi-Camera Ingestion** | ✅ Complete | Ingests RTSP, webcam, HTTP streams, or video files. A camera that fails shows NO INPUT and retries — it is never replaced by another feed. |
| **YOLO26s & YOLO11s ONNX Backbone** | ✅ Complete | High-accuracy detection for persons and dogs with CUDA GPU / CPU fallback. |
| **Animal Class Normalization** | ✅ Complete | Maps quadruped classes (cat, cow, horse, sheep) to dog so street dogs are never missed. |
| **ByteTrack Tracking** | ✅ Complete | Tracks people and dogs with persistent track IDs across frames. |
| **Unauthorized Access Classifier** | ✅ Complete | Validates camera violations based on schedules in `config/schedules.yaml`. |
| **Violence Classifier** | ✅ Integrated | YOLO11s-pose skeletons → 10 interaction/motion features × 32 frames → bidirectional GRU (port of aasthac26/violence-detection). Runs in its own worker thread; fires on 4 positive windows in a row. |
| **Dog Threat & Overlap Classifier** | ✅ Complete | Real-time acceleration surge (>10 px/frame²), thrashing variance (>0.03), and 35px proximity risk scoring (0-100). |
| **Cross-Device Federated Learning** | ✅ Complete | Flower FedAvg multi-laptop network, local dataset ingestion, and non-IID edge mimicry engine. |
| **Edge Deduplication** | ✅ Complete | Local confidence and camera cooldown gates suppress burst alarms. |
| **5-Layer Central Middleware** | ✅ Complete | Full funnel (Sensitivity, Enrichment, Redis Dedup, PostgreSQL/Qdrant suppression, Tiering). |
| **Live OpenCV Preview HUD** | ✅ Complete | Real-time `PERSONS: X  DOGS: Y` counter, multi-color bounding boxes, and dynamic Risk Scores. |
| **Automated Test Coverage** | ✅ Complete | **44/44** Prototype + **51/51** Alert Engine + **6/6** FL tests passing (100%). |

---

## ⚙️ Quick Start Setup

Ensure you have **Python 3.10 to 3.12**, **uv** (for Python package management), and **Docker Desktop** installed.

### 1. Configure the Alert Engine (`ZAIgaurd-alert-engine`)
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

### 2. Configure the Prototype (`Zaiguard-Prototype`)
1. Open a second terminal and navigate to the prototype folder:
   ```bash
   cd Zaiguard-Prototype
   ```
2. Synchronize dependencies using `uv`:
   ```bash
   uv sync
   ```

---

## 🚀 Running the Integrated System

### Step 1: Start Infrastructure Containers (Docker)
In `ZAIgaurd-alert-engine`:
```powershell
cd ZAIgaurd-alert-engine
docker compose up -d
```
*Port mappings:* PostgreSQL on `5433`, Redis on `6381`, Qdrant on `6335` (containers `zaiguard_final_*`). These are unique to this project, so it can run alongside other Postgres/Redis/Qdrant stacks; they match `ZAIgaurd-alert-engine/.env.example`.

### Step 2: Start the Alert Engine Backend
```powershell
cd ZAIgaurd-alert-engine
.\z_env\Scripts\activate
uvicorn main:app --host 0.0.0.0 --port 8000
```
*Access the Swagger API documentation at: http://localhost:8000/docs.*

### Step 3: Start the Edge Prototype
In a separate terminal:
```powershell
cd Zaiguard-Prototype
.\.venv\Scripts\activate
python main.py
```
*(Use `python main.py --no-preview` if running headless without GUI).*

### Step 4: Start Cross-Device Federated Learning (Optional)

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

### Step 5: Start the Operator Dashboard
```powershell
python run_system.py --dashboard
```
Opens on **http://localhost:3000** (API on :8100). The first run installs and builds the
frontend. Sign in with `ADMIN_USERNAME` / `ADMIN_PASSWORD` from `dashboard-backend/.env`
(defaults `admin` / `zaiguard-admin` — change them; copy `.env.example` first).

The dashboard shows live alerts (with a sound and banner for CRITICAL), evidence clips, one-click
confirm / dismiss that teaches the alert engine, live camera tiles, deep analytics (pipeline
funnel, heatmaps, precision, response time, threshold what-if), suppression rules, engine
settings (admins) and system health — in light or dark mode, with an accessible-display panel.

| Service | Port |
|---|---|
| Dashboard (Next.js) | 3000 |
| Dashboard API (FastAPI) | 8100 (WebSocket `/ws/events`) |
| Alert engine | 8000 |
| PostgreSQL / Redis / Qdrant | 5433 / 6381 / 6335 |
| FL coordinator | 8080 |

Production camera configs should set `allow_fallback: false` on each camera in
`Zaiguard-Prototype/config/cameras.yaml`, so a broken camera shows **NO INPUT** instead of
silently falling back to a local webcam.

---

## 🧪 Verification & Testing

### Everything, end to end
```powershell
python run_all_tests.py           # all 10 stages (needs Docker); ~15 min
python run_all_tests.py --quick   # unit + contract + dashboard unit tests, no Docker
```
Stages: module unit tests · cross-module contracts · alert engine on a fresh database ·
prototype → engine · federated learning (real Flower run) · prototype on real video with a
real YOLO model · dog detector CLI · dashboard API · dashboard UI (TypeScript + Vitest) ·
dashboard end-to-end in a real browser (Playwright, incl. accessibility scans in light and dark).
Each stage writes a log and JUnit XML to `e2e_tests/reports/`. Tests use their own containers
and ports, never your development data.

### Test Suite: Alert Engine
To verify the central 5-layer pipeline (throwaway test databases, never your dev data):
```bash
docker compose -p zaiguard_e2e -f e2e_tests/docker-compose.e2e.yml up -d --wait
cd ZAIgaurd-alert-engine
z_env\Scripts\pytest tests/
cd ..
docker compose -p zaiguard_e2e -f e2e_tests/docker-compose.e2e.yml down -v
```

### Test Suite: Prototype
To verify edge analytics, classifiers, and telemetry:
```bash
cd Zaiguard-Prototype
.\.venv\Scripts\pytest tests/
```

### Test Suite: Federated Learning
To verify the cross-device FL network and mimic dataset engine:
```bash
cd FL-Project
.\.venv\Scripts\pytest tests/
```

---

## 📂 Repository Documentation Guide
* **[INTEGRATION_GUIDE.md](INTEGRATION_GUIDE.md)**: Deep dive into the integration protocol, schema versioning, and client configuration.
* **[Zaiguard-Prototype/remainingShikhar.md](Zaiguard-Prototype/remainingShikhar.md)**: Task list tracker detailing completed items and future tasks.
* **[Zaiguard-Prototype/FUTURE_IMPLEMENTATION_GUIDE.md](Zaiguard-Prototype/FUTURE_IMPLEMENTATION_GUIDE.md)**: Architectural guide for upcoming features (dashboard, storage adapters, federated learning).
