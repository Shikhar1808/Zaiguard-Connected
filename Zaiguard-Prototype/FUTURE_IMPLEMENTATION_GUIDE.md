# Future Implementation Guide — Zaiguard Surveillance System

This document covers everything that's **not yet built** and explains how to
implement each piece and wire it into the existing project. The task tracker
with status for every item is `remainingShikhar.md`.

> **Current state (30 Nov 2026):** `unauth_access`, `dog_attack` and `violence`
> run end-to-end (ingestion → backbone → classifiers → deduplicator → alerter →
> Alert Engine). `road_accident` is integrated but switched off (see §5.4).
> **Section 0 lists problems found in testing — fix those before tuning anything.**

---

## Table of Contents

0. [Priority Fixes Found in Testing (Nov 2026)](#0-priority-fixes-found-in-testing-nov-2026)
1. [Streaming Source Setup (RTSP / Remote Cameras)](#1-streaming-source-setup)
2. [FastAPI Dashboard Backend](#2-fastapi-dashboard-backend)
3. [Next.js Frontend](#3-nextjs-frontend)
4. [Full Working Alert System (Storage Backends)](#4-full-working-alert-system)
5. [Classifier Pipelines (Violence, Dog Attack, Road Accident)](#5-remaining-pipelines)
6. [Federated Learning](#6-federated-learning)
7. [Integration Map — How Everything Connects](#7-integration-map)

---

## 0. Priority Fixes Found in Testing (Nov 2026)

Found while testing the violence integration on the upstream sample videos.
Order: **0.1 → 0.2 → 0.3 → 0.4 → 0.5**. Run `.venv/Scripts/python -m pytest -q tests/`
after each (69 passing before). Tracker IDs: N1, N4, N2, N5, N3.

### 0.1 GPU is never used (tracker N1)

**Problem:** The laptop has an RTX 3050, but ONNX Runtime only reports
`['AzureExecutionProvider', 'CPUExecutionProvider']`, so every model runs on
the CPU (CPU ~95 %, GPU 0 %). `pyproject.toml` lists both `onnxruntime` and
`onnxruntime-gpu`; both install into the same `onnxruntime/` folder and the CPU
wheel overwrote the GPU one. The CUDA 12 / cuDNN 9 DLLs are also missing.
`_build_session` falls back to CPU without saying so.

**Fix:**
```toml
# pyproject.toml — remove "onnxruntime>=1.17", keep only:
"onnxruntime-gpu[cuda,cudnn]>=1.24.3",   # pulls NVIDIA CUDA/cuDNN as pip wheels
```
```bash
# uv run is broken on this machine → target the venv directly
uv pip uninstall --python .venv/Scripts/python onnxruntime onnxruntime-gpu
uv pip install   --python .venv/Scripts/python "onnxruntime-gpu[cuda,cudnn]>=1.24.3"
```
```python
# inference/backbone.py — _build_session(), before creating the CUDA session
if hasattr(ort, "preload_dlls"):
    ort.preload_dlls()                       # finds the pip-installed CUDA/cuDNN DLLs
...
log.info("ONNX session {} → {}", model_path, sess.get_providers()[0])   # make CPU fallback visible
```
**Check:** `CUDAExecutionProvider` is listed; every session logs CUDA; pose
(yolo11s-pose, 640) drops from ~65–100 ms to ~10 ms. Don't reinstall while a
test or benchmark is running.

### 0.2 ONNX sessions fight over CPU threads (tracker N4)

**Problem:** Each session uses default `SessionOptions`, so the backbone, pose
and GRU sessions each start a full spinning thread pool. Pose+GRU took
**511 ms** per frame next to the backbone, vs **71 ms** with spinning off. Live,
the violence worker fell ~4 s behind and dropped frames.

**Fix (still needed after 0.1 — it's the CPU fallback path):**
```python
# inference/backbone.py — _build_session()
so = ort.SessionOptions()
so.add_session_config_entry("session.intra_op.allow_spinning", "0")
so.intra_op_num_threads = 4                  # optional cap; tune on the target machine
sess = ort.InferenceSession(model_path, sess_options=so, providers=...)   # both CUDA and CPU branches
```
**Check:** `ViolenceClassifier.process()` p50 on CPU at 640 px ≈ 100 ms; a 45 s
live run on a sample video logs no "frames dropped".

### 0.3 Backbone feeds BGR instead of RGB (tracker N2)

**Problem:** OpenCV frames are BGR; YOLOv8n expects RGB. `_preprocess` in
`inference/backbone.py` never converts, so persons are missed — found in 0 % of
`nonviolence.mp4` frames (93 % after converting) and 33 % of `violence.mp4`
(59 %). This weakens **every** classifier: unauth, dog and violence (violence
only runs pose when the backbone sees a person).

**Fix (1 line + a test):**
```python
def _preprocess(frame, size):
    H, W = frame.shape[:2]
    resized = cv2.cvtColor(cv2.resize(frame, size), cv2.COLOR_BGR2RGB)
    ...
```
Test: a pure-red BGR frame must reach the model with red in channel 0.
Later (measure first): `_preprocess` stretches the frame; ultralytics
letterboxes with grey padding (see `letterbox()` in `classifiers/violence.py`).

**Check:** re-run the 3 sample videos — more people found, and re-check
`nonviolence.mp4` for false violence alerts (the upstream model itself raises
one there).

### 0.4 Violence alert can fire with nobody in it (tracker N5)

**Problem:** `ViolenceClassifier.process()` fires on window history alone. If
the current frame has no matched person, the alert has `involved_ids=[]` and a
full-frame box (seen live: p=0.70, people=0).

**Fix:** keep scoring windows, but only fire on a frame with ≥1 matched person:
```python
# classifiers/violence.py — process(), before the cooldown check
if run < self.cfg.violence_min_consecutive or not frame_dict:
    return None
```
Test: a window history at run ≥ 4 with no persons in the frame → no alert.

### 0.5 Choose detections per camera (tracker N3, demo)

**Problem:** Each classifier picks cameras differently — unauth via
`schedules.yaml` (all entries commented out, so it fires nowhere), violence /
road_accident via `extensions.classifiers.<name>.cameras`, dog_attack always on
every camera. The demo needs "unauth on cam 2, dog on cam 1" by editing one list.

**Design:**
```yaml
# config/cameras.yaml
cameras:
  - camera_id: cam_01
    detect: [dog_attack]
  - camera_id: phone_01
    detect: [unauth_access, violence]
```
- `detect` missing → all enabled classifiers; `detect: []` → preview only.
- Allowed: `unauth_access`, `dog_attack`, `violence`, `road_accident`; a typo
  fails at startup (validator on `CameraConfig`).
- Listing `unauth_access` without a `schedules.yaml` entry → always restricted
  (any person alerts); a schedule entry wins if present.
- `extensions.classifiers.<name>.enabled` still decides whether the model loads.

**Steps:**
1. `core/config_loader.py`: `CameraConfig.detect: list[str] | None = None` + validator.
2. `inference/classifier_runner.py`: take `detect: dict[str, set[str] | None]`; in the
   loop skip a classifier whose `event_type` isn't in that camera's set.
3. `core/pipeline.py`: build the map from `cfg.cameras`; add
   `CameraSchedule(camera_id=..., restricted=True, allowed=[])` for cameras that
   list unauth without a schedule.
4. Remove the per-classifier `cameras` filter from `violence.py`, `road_accident.py`,
   `thresholds.yaml` and `pipeline.py`.
5. Tests: routing, typo rejected, unauth-without-schedule fires, no `detect` = all.

### 0.6 Issues from the pre-`main` evaluation (30 Nov 2026)

Tracked in `remainingShikhar.md` section **E** (E1–E10) with evidence and fixes.
Most urgent for a demo: **E1** (Settings save fails on duplicate `tier_config`
rows — fix A1 first) and **E4** (CPU saturation — do §0.1 + §0.2).

### 0.7 Testing safety note

`StorageCleanup` deletes `outputs/clips|alerts/<date>` folders older than
`retention_days` (30) **at every startup**, with `shutil.rmtree` (no Recycle
Bin). A test run on 30 Nov removed 108 files from Jul/Aug that way. For test runs
set `retention_days: 0` in the test config, or back up `outputs/` first.
Also: the FL simulation test overwrites `models/fl/canine_threat_head.pt`, and
the engine tests wipe the dev Qdrant `dismissed_alerts` collection (tracker E3).

---

## 1. Streaming Source Setup

### 1.1 Same network (simplest)

If your machine and IP camera are on the same LAN/Wi-Fi:

```yaml
# config/cameras.yaml
cameras:
  - camera_id: cam_01
    label: Front entrance
    source: rtsp://admin:password@192.168.1.100:554/stream1
    enabled: true
    fps_cap: 25
    width: 1920
    height: 1080
```

That's it. `ingestion/source_resolver.py` handles RTSP natively via OpenCV.

### 1.2 Different network (camera is remote)

When the camera is on a completely different network (different location,
different ISP), you need a network bridge. Options ranked by ease of use:

#### Option A — Tailscale (recommended, 5 min setup)

1. Install [Tailscale](https://tailscale.com) on your dev machine
2. Install Tailscale on **any device** at the camera's site (laptop, Raspberry Pi, NVR, etc.)
3. On that device, enable subnet routing:
   ```bash
   tailscale up --advertise-routes=192.168.1.0/24
   ```
4. Approve the subnet route in the [Tailscale admin console](https://login.tailscale.com/admin/machines)
5. Your dev machine can now reach `192.168.1.100` (the camera) as if it were local
6. Use the camera's local IP in `cameras.yaml` — no URL changes needed

**Why this works:** Tailscale creates an encrypted WireGuard tunnel between
both devices. The subnet router forwards traffic to the camera's LAN.

#### Option B — Port forwarding

1. On the router at the camera's location, forward external port `9554` → `192.168.1.100:554`
2. Get the public IP of that network (or set up DDNS like `mycam.ddns.net`)
3. Use: `source: rtsp://admin:pass@mycam.ddns.net:9554/stream1`

⚠️ **Security risk**: RTSP is unencrypted. Anyone who finds your public IP
can sniff the stream. Only use for short-term demos, never in production.

#### Option C — SSH tunnel

```bash
# On your dev machine — forwards local port 9554 to camera via remote host
ssh -L 9554:192.168.1.100:554 user@remote-public-ip
```
Then use: `source: rtsp://admin:pass@localhost:9554/stream1`

#### Option D — RTSP relay with MediaMTX

Install [MediaMTX](https://github.com/bluenviern/mediamtx) on a machine at the
camera's site:

```yaml
# mediamtx.yml
paths:
  cam01:
    source: rtsp://admin:pass@192.168.1.100:554/stream1
```

Then expose MediaMTX over Tailscale/VPN/port-forward. Your dev machine connects
to the relay instead of the camera directly. Benefits: transcoding, bandwidth
control, reconnect handling.

#### Option E — Phone as a test camera

For quick testing without hardware:
- **Android**: Install "IP Webcam" → starts an RTSP server on your phone
- **iOS**: Install "RTSP Camera Server"
- Both devices must be on the same Wi-Fi
- Use the URL the app shows (e.g., `rtsp://192.168.1.42:8080/h264`)

### 1.3 How it connects to the project

No code changes needed. The entire streaming setup is config-driven:

```
cameras.yaml  →  ingestion/source_resolver.py  →  ingestion/rtsp_reader.py
                         ↓
              Falls back through: RTSP → file → HTTP → device:0–7
              Shows "NO INPUT" placeholder if all fail
              Retries every 5s in background
```

The source resolver (`ingestion/source_resolver.py`) already handles:
- RTSP URLs (any format)
- Local video files
- HTTP streams (MJPEG)
- USB webcams (`device:N`)
- Auto-fallback between all of the above

### 1.4 Common RTSP URL patterns by manufacturer

| Brand | Typical URL |
|---|---|
| Hikvision | `rtsp://admin:pass@IP:554/Streaming/Channels/101` |
| Dahua | `rtsp://admin:pass@IP:554/cam/realmonitor?channel=1&subtype=0` |
| Reolink | `rtsp://admin:pass@IP:554/h264Preview_01_main` |
| Axis | `rtsp://root:pass@IP/axis-media/media.amp` |
| Generic ONVIF | Check camera's web UI under Network → RTSP settings |

### 1.5 Troubleshooting streams

| Symptom | Likely cause | Fix |
|---|---|---|
| "NO INPUT" in preview | Wrong URL, firewall, or camera offline | Test URL with VLC first: Media → Open Network Stream |
| Frame drops / lag | Network bandwidth too low for full resolution | Lower `width`/`height` in `cameras.yaml` or use sub-stream URL |
| Green/corrupted frames | H.265 codec (OpenCV can't decode) | Switch camera to H.264 in its admin panel |
| Works in VLC but not here | Camera needs TCP transport | OpenCV defaults to TCP, should work — check if camera limits connections |

---

## 2. FastAPI Dashboard Backend

### 2.1 Overview

A REST API that serves alert data, camera status, and media files. FastAPI
and Uvicorn are already in `pyproject.toml` — no new dependencies needed.

### 2.2 File structure to create

```
dashboard/
├── __init__.py          (already exists, empty)
├── app.py               FastAPI application factory
├── routers/
│   ├── __init__.py
│   ├── alerts.py        GET /api/alerts, GET /api/alerts/{id}
│   ├── cameras.py       GET /api/cameras, GET /api/cameras/{id}/status
│   ├── clips.py         GET /api/clips/{path} — serve media files
│   └── ws.py            WebSocket /ws/alerts — real-time push
├── services/
│   ├── __init__.py
│   ├── alert_service.py     reads JSONL / JSON files (Phase 1) or DB (Phase 2)
│   └── camera_service.py    reads config + status board
├── models/
│   ├── __init__.py
│   └── responses.py     Pydantic response models for the API
└── main.py              Entry point: uvicorn.run(...)
```

### 2.3 Phase 1 — JSONL-backed (no database needed)

This phase reads directly from the files the pipeline already writes.

#### `dashboard/app.py`

```python
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware

def create_app() -> FastAPI:
    app = FastAPI(title="Zaiguard Dashboard", version="1.0.0")

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:3000"],  # Next.js dev server
        allow_methods=["*"],
        allow_headers=["*"],
    )

    from dashboard.routers import alerts, cameras, clips
    app.include_router(alerts.router, prefix="/api")
    app.include_router(cameras.router, prefix="/api")
    app.include_router(clips.router, prefix="/api")

    return app
```

#### Key API endpoints

| Method | Path | What it does |
|---|---|---|
| `GET` | `/api/alerts` | List alerts from `alert_log.jsonl` with pagination (`?page=1&size=20`), filters (`?camera_id=cam_01&severity=high&from=2026-07-01&to=2026-07-03`) |
| `GET` | `/api/alerts/{alert_id}` | Full alert JSON from `outputs/alerts/YYYY-MM-DD/{alert_id}.json` |
| `GET` | `/api/cameras` | List all cameras from config with current schedule status |
| `GET` | `/api/clips/{filename}` | Serve snapshot JPEGs and clip MP4s via `FileResponse` |
| `GET` | `/api/stats` | Aggregate stats: alerts per hour, per camera, severity breakdown |
| `WS`  | `/ws/alerts` | Real-time WebSocket push of new alerts as they fire |

#### `dashboard/routers/alerts.py` (core logic)

```python
import json
from pathlib import Path
from fastapi import APIRouter, Query

router = APIRouter(tags=["alerts"])

ALERT_LOG = Path("outputs/alerts/alert_log.jsonl")
ALERT_DIR = Path("outputs/alerts")

@router.get("/alerts")
def list_alerts(
    page: int = Query(1, ge=1),
    size: int = Query(20, ge=1, le=100),
    camera_id: str | None = None,
    severity: str | None = None,
):
    if not ALERT_LOG.exists():
        return {"alerts": [], "total": 0}

    lines = ALERT_LOG.read_text().strip().split("\n")
    alerts = [json.loads(line) for line in reversed(lines)]  # newest first

    # Filter
    if camera_id:
        alerts = [a for a in alerts if a.get("camera_id") == camera_id]
    if severity:
        alerts = [a for a in alerts if a.get("severity") == severity]

    total = len(alerts)
    start = (page - 1) * size
    return {"alerts": alerts[start:start+size], "total": total, "page": page}

@router.get("/alerts/{alert_id}")
def get_alert(alert_id: str):
    # Search date directories for the full JSON
    for date_dir in sorted(ALERT_DIR.iterdir(), reverse=True):
        if not date_dir.is_dir():
            continue
        path = date_dir / f"{alert_id}.json"
        if path.exists():
            return json.loads(path.read_text())
    return {"error": "Alert not found"}, 404
```

#### Running the dashboard

```python
# dashboard/main.py
import uvicorn
from dashboard.app import create_app

app = create_app()

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
```

```bash
uv run -m dashboard.main
# Dashboard at http://localhost:8000
# API docs at http://localhost:8000/docs (auto-generated by FastAPI)
```

#### Real-time alerts via WebSocket

```python
# dashboard/routers/ws.py
import asyncio
import json
from fastapi import APIRouter, WebSocket
from watchfiles import awatch  # pip install watchfiles

router = APIRouter()

@router.websocket("/ws/alerts")
async def alert_stream(ws: WebSocket):
    await ws.accept()
    alert_log = Path("outputs/alerts/alert_log.jsonl")
    last_size = alert_log.stat().st_size if alert_log.exists() else 0

    # Watch for file changes and push new lines
    async for _ in awatch(alert_log):
        current_size = alert_log.stat().st_size
        if current_size > last_size:
            with open(alert_log) as f:
                f.seek(last_size)
                new_lines = f.readlines()
            for line in new_lines:
                await ws.send_text(line.strip())
            last_size = current_size
```

### 2.4 Phase 2 — Database-backed (after storage backends)

Replace `alert_service.py` to query TimescaleDB instead of reading JSONL.
The API contract stays identical — the frontend doesn't change at all.

### 2.5 How it connects to the project

Two options for running the dashboard:

**Option A — Standalone process (recommended for development)**
```bash
# Terminal 1: Run the pipeline
uv run main.py

# Terminal 2: Run the dashboard
uv run -m dashboard.main
```

**Option B — Integrated into the pipeline**
Add to `core/pipeline.py`:
```python
if cfg.extensions.get("dashboard", {}).get("enabled"):
    import threading, uvicorn
    from dashboard.app import create_app
    dash_cfg = cfg.extensions["dashboard"]
    dash_app = create_app()
    threading.Thread(
        target=uvicorn.run,
        args=(dash_app,),
        kwargs={"host": dash_cfg["host"], "port": dash_cfg["port"]},
        daemon=True,
    ).start()
```

Then enable in `config/thresholds.yaml`:
```yaml
extensions:
  dashboard:
    enabled: true
    host: "0.0.0.0"
    port: 8000
```

---

## 3. Next.js Frontend

### 3.1 Overview

A modern React-based frontend that consumes the FastAPI backend. Provides
a polished UI for alert browsing, camera monitoring, and analytics.

### 3.2 Setup

```bash
# From the project root
cd dashboard
npx -y create-next-app@latest frontend --typescript --tailwind --app --src-dir --no-eslint --import-alias "@/*"
cd frontend
npm install
```

### 3.3 Pages to build

```
dashboard/frontend/src/app/
├── page.tsx                    Home / overview dashboard
├── alerts/
│   ├── page.tsx                Alert list with filters and search
│   └── [id]/page.tsx           Single alert detail view
├── cameras/
│   ├── page.tsx                Camera grid with live status
│   └── [id]/page.tsx           Single camera view + its alert history
├── analytics/
│   └── page.tsx                Charts: alerts over time, heatmaps
└── layout.tsx                  Sidebar navigation, dark theme
```

### 3.4 Key components

| Component | Purpose |
|---|---|
| `AlertCard` | Card showing severity badge, camera name, timestamp, thumbnail |
| `AlertTable` | Sortable/filterable table of alerts |
| `CameraGrid` | Grid of camera tiles showing status (active/restricted/offline) |
| `AlertTimeline` | Time-series chart of alert frequency (use `recharts` or `chart.js`) |
| `HeatmapView` | Hour × Camera heatmap of alert density |
| `ClipPlayer` | Video player for alert clips (HTML5 `<video>` for MP4s) |
| `LiveBadge` | Real-time alert count via WebSocket |
| `SeverityBadge` | Color-coded severity indicator (low/medium/high/critical) |

### 3.5 API integration

```typescript
// dashboard/frontend/src/lib/api.ts
const API_BASE = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

export async function getAlerts(params?: {
  page?: number;
  size?: number;
  camera_id?: string;
  severity?: string;
}) {
  const query = new URLSearchParams(params as any).toString();
  const res = await fetch(`${API_BASE}/api/alerts?${query}`);
  return res.json();
}

export async function getAlert(id: string) {
  const res = await fetch(`${API_BASE}/api/alerts/${id}`);
  return res.json();
}

export function subscribeAlerts(onAlert: (alert: any) => void) {
  const ws = new WebSocket(`ws://localhost:8000/ws/alerts`);
  ws.onmessage = (e) => onAlert(JSON.parse(e.data));
  return ws;
}
```

### 3.6 Running

```bash
# Terminal 1: Pipeline
uv run main.py

# Terminal 2: FastAPI backend
uv run -m dashboard.main

# Terminal 3: Next.js frontend
cd dashboard/frontend && npm run dev
# Opens at http://localhost:3000
```

### 3.7 How it connects

```
┌─────────────┐     RTSP/USB      ┌──────────────────┐
│  IP Camera   │ ────────────────→ │  Pipeline         │
└─────────────┘                    │  (main.py)        │
                                   │                   │
                                   │  Writes:          │
                                   │  • alert_log.jsonl│
                                   │  • full JSONs     │
                                   │  • clip MP4s      │
                                   └───────┬───────────┘
                                           │ reads files
                                   ┌───────▼───────────┐
                                   │  FastAPI Backend   │
                                   │  (localhost:8000)  │
                                   │  /api/alerts       │
                                   │  /api/cameras      │
                                   │  /ws/alerts        │
                                   └───────┬───────────┘
                                           │ HTTP / WS
                                   ┌───────▼───────────┐
                                   │  Next.js Frontend  │
                                   │  (localhost:3000)  │
                                   └───────────────────┘
```

---

## 4. Full Working Alert System

### 4.1 Current state

The alert system already works end-to-end:

```
Classifier → AlertCandidate → Deduplicator → ConfirmedAlert → Alerter
                                                                  ↓
                                                    ┌─────────────┴──────────────┐
                                                    │ ✅ Log line (loguru)       │
                                                    │ ✅ Compact JSONL           │
                                                    │ ✅ Full JSON per alert     │
                                                    │ ✅ Snapshot JPEG           │
                                                    │ ✅ Clip MP4/JPEG sequence  │
                                                    │ ❌ Redis Stream            │
                                                    │ ❌ TimescaleDB             │
                                                    │ ❌ Qdrant vector store     │
                                                    └────────────────────────────┘
```

### 4.2 Adding Redis Streams (real-time push)

**Purpose:** Enables real-time alert broadcasting to the dashboard and any
other subscriber.

**Dependencies to add:**
```bash
uv add redis
```

**Create `storage/redis_stream.py`:**

```python
import json
import redis
from core.packets import ConfirmedAlert
from core.logger import log

class RedisAlertStream:
    def __init__(self, url: str = "redis://localhost:6379", stream: str = "alerts"):
        self.client = redis.from_url(url)
        self.stream = stream

    def publish(self, alert: ConfirmedAlert) -> None:
        """Publish alert to Redis Stream for real-time subscribers."""
        data = {
            "alert_id": alert.alert_id,
            "event_type": alert.event_type,
            "camera_id": alert.camera_id,
            "confidence": str(alert.confidence),
            "severity": alert.meta.severity,
            "ts_iso": alert.ts_iso,
            "snapshot_path": alert.snapshot_path or "",
            "clip_path": alert.clip_path or "",
        }
        try:
            self.client.xadd(self.stream, data, maxlen=10000)
        except Exception as exc:
            log.warning("Redis publish failed: {}", exc)
```

**Wire into `postproc/alerter.py`:**
```python
# In Alerter.__init__:
redis_cfg = config.extensions.get("storage", {}).get("redis", {})
if redis_cfg.get("enabled"):
    from storage.redis_stream import RedisAlertStream
    self._redis = RedisAlertStream(url=redis_cfg["url"])

# In Alerter._dispatch:
if hasattr(self, "_redis"):
    self._redis.publish(alert)
```

### 4.3 Adding TimescaleDB (structured time-series storage)

**Purpose:** Persistent, queryable storage for alerts with time-series
superpowers (automatic partitioning, downsampling, retention policies).

**Dependencies to add:**
```bash
uv add psycopg2-binary  # or asyncpg for async
```

**Create `storage/timescaledb.py`:**

```python
import json
import psycopg2
from core.packets import ConfirmedAlert
from core.logger import log

class TimescaleAlertStore:
    def __init__(self, dsn: str):
        self.conn = psycopg2.connect(dsn)
        self._ensure_table()

    def _ensure_table(self):
        with self.conn.cursor() as cur:
            cur.execute("""
                CREATE TABLE IF NOT EXISTS alerts (
                    alert_id     TEXT PRIMARY KEY,
                    ts           TIMESTAMPTZ NOT NULL,
                    event_type   TEXT NOT NULL,
                    camera_id    TEXT NOT NULL,
                    track_id     INTEGER,
                    confidence   DOUBLE PRECISION,
                    severity     TEXT,
                    camera_label TEXT,
                    clip_path    TEXT,
                    snapshot_path TEXT,
                    meta         JSONB,
                    embeddings   JSONB
                );
            """)
            # Convert to hypertable for time-series partitioning
            cur.execute("""
                SELECT create_hypertable('alerts', 'ts',
                    if_not_exists => TRUE,
                    migrate_data => TRUE);
            """)
            self.conn.commit()

    def upsert(self, alert: ConfirmedAlert) -> None:
        with self.conn.cursor() as cur:
            cur.execute("""
                INSERT INTO alerts (alert_id, ts, event_type, camera_id,
                    track_id, confidence, severity, camera_label,
                    clip_path, snapshot_path, meta, embeddings)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (alert_id) DO NOTHING
            """, (
                alert.alert_id, alert.ts_iso, alert.event_type,
                alert.camera_id, alert.track_id, alert.confidence,
                alert.meta.severity, alert.meta.camera_label,
                alert.clip_path, alert.snapshot_path,
                alert.meta.model_dump_json(),
                alert.embeddings.model_dump_json(),
            ))
            self.conn.commit()
```

### 4.4 Adding Qdrant (vector similarity search)

**Purpose:** "Find alerts similar to this one" — by appearance, location,
or time of day. Uses the embeddings already computed in `AlertEmbeddings`.

**Dependencies to add:**
```bash
uv add qdrant-client
```

**Create `storage/qdrant.py`:**

```python
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance, VectorParams, PointStruct, NamedVector
)
from core.packets import ConfirmedAlert
from core.logger import log

class QdrantAlertStore:
    def __init__(self, url: str, collection: str = "alerts"):
        self.client = QdrantClient(url=url)
        self.collection = collection
        self._ensure_collection()

    def _ensure_collection(self):
        collections = [c.name for c in self.client.get_collections().collections]
        if self.collection not in collections:
            self.client.create_collection(
                collection_name=self.collection,
                vectors_config={
                    "appearance": VectorParams(size=128, distance=Distance.COSINE),
                    "spatial":    VectorParams(size=6,   distance=Distance.EUCLID),
                    "temporal":   VectorParams(size=4,   distance=Distance.COSINE),
                },
            )

    def upsert(self, alert: ConfirmedAlert) -> None:
        emb = alert.embeddings
        # Skip if no real embeddings
        if not emb.appearance_embedding:
            return
        try:
            self.client.upsert(
                collection_name=self.collection,
                points=[PointStruct(
                    id=alert.alert_id,
                    vector={
                        "appearance": emb.appearance_embedding,
                        "spatial":    emb.spatial_embedding,
                        "temporal":   emb.temporal_embedding,
                    },
                    payload={
                        "event_type": alert.event_type,
                        "camera_id":  alert.camera_id,
                        "severity":   alert.meta.severity,
                        "ts_iso":     alert.ts_iso,
                    },
                )],
            )
        except Exception as exc:
            log.warning("Qdrant upsert failed: {}", exc)
```

### 4.5 Wiring all storage backends

All three follow the same pattern — add to `Alerter._dispatch()`, gated
by config:

```python
# postproc/alerter.py — updated _dispatch method
def _dispatch(self, alert: ConfirmedAlert) -> None:
    self._dispatch_log(alert)
    self._dispatch_jsonl(alert)
    self._dispatch_full_json(alert)
    # Storage backends (enabled via config/thresholds.yaml extensions)
    if self._redis:
        self._redis.publish(alert)
    if self._timescale:
        self._timescale.upsert(alert)
    if self._qdrant:
        self._qdrant.upsert(alert)
```

Enable in `config/thresholds.yaml`:
```yaml
extensions:
  storage:
    timescaledb:
      enabled: true
      dsn: "postgresql://user:pass@localhost:5432/zaiguard"
    qdrant:
      enabled: true
      url: "http://localhost:6333"
      collection: alerts
    redis:
      enabled: true
      url: "redis://localhost:6379"
```

---

## 5. Remaining Pipelines

### 5.1 How classifiers work in this project

Every classifier follows the same pattern (see `docs/PIPELINE_CONTRACT.md`):

```
BaseClassifier subclass  →  receives TrackPacket  →  emits AlertCandidate
```

The infrastructure handles everything else (deduplication, alerting, storage).
You only write the detection logic.

### 5.2 `classifiers/violence.py` — ✅ integrated (Nov 2026)

Port of https://github.com/aasthac26/violence-detection.

- **Models** (`models/`, gitignored): `yolo11s-pose.onnx` (skeletons),
  `violence_gru_combined_best.onnx` (bidirectional GRU, `features [B,32,10]` →
  logit), `feature_mean_combined.npy` / `feature_std_combined.npy` (z-score stats
  from the repo's `models/` folder — without them every output is wrong).
- **Per frame:** pose only if the backbone sees a person → each skeleton takes
  the backbone person track it overlaps most (IoU ≥ 0.3) → 10 features
  (`classifiers/violence_features.py`, verbatim copy of upstream `features.py` —
  don't edit it) → 32-frame window → GRU → sigmoid.
- **Fire:** 4 windows in a row with p > 0.5 among the last 8, then a 30 s
  per-camera cooldown. Runs in its own worker thread so pose never blocks the
  other classifiers.
- **Config:** `violence_*` in `thresholds.yaml`;
  `extensions.classifiers.violence` (enabled, model paths, cameras).

**Test results (upstream sample videos, CPU, every frame, pose 640):**

| Video | Upstream | Ours |
|---|---|---|
| violence.mp4 | alert 1.13 s | alert 1.13 s (corr 0.52 — backbone misses people, §0.3) |
| violence2.mp4 | alert 1.50 s | alert 1.13 s (corr 0.78) |
| nonviolence.mp4 | **false alert** | no alert — but only because 0 people were found (§0.3) |

**Still to do:**
1. §0.1–§0.4 above.
2. **Frame rate:** trained on ~30 fps video; features are per-frame
   velocities, so skipped frames raise the score (violence2 mean p: 0.44 at
   30 fps, 0.55 at 15, 0.88 at 5). Keep `motion_sample_fps` near 25–30 and
   `motion_threshold: 0` on violence cameras, and avoid frame drops.
3. **CPU setting until the GPU works:** `violence_pose_size: 480` gives almost
   the same results as 640 at half the cost (pose 36 vs 65 ms); 384 starts to drift.
4. **Tune on our own cameras:** the upstream model false-alarms on its own
   non-violent sample. Measure on our footage, then raise `violence_score` or
   `violence_min_consecutive` if needed.
5. IDs come from YOLOv8n tracks, not the pose model's own tracker, so results
   can differ slightly from upstream. Upstream repo has no stated licence;
   YOLO11 is AGPL-3.0.

### 5.3 `classifiers/dog_threat.py` — ✅ integrated (teammate, Nov 2026)

Acceleration surge, aspect-ratio "thrashing" and dog–person overlap, scored
0–100. Runs on every camera today (no camera filter — §0.5 fixes that). Its
federated-learning feature recording only runs when
`extensions.federated.enabled: true` (default false). Backbone maps
cat/horse/sheep/cow to dog (classes 15–19 → 16).

### 5.4 `classifiers/road_accident.py` — integrated, **switched off**

`models/crash_type_model.onnx` (ResNet18 over 32 frames, ImageNet-normalised
224×224 RGB) outputs **5 crash types**: `0 sideswipe, 1 rear_end, 2 single,
3 head_on, 4 t_bone`. There is **no "no crash" class**, so the model can only
say what kind of crash happened, not whether one happened. The old score
(1 − p[class 0]) is meaningless, so `road_accident.enabled: false`.

**To turn it back on, add a crash trigger:**
1. **Trigger from vehicle tracks (recommended):** the backbone tracks vehicles
   (car, motorcycle, bus, truck, bicycle). Per vehicle pair: boxes overlapping
   (IoU > 0) + a sudden speed drop (e.g. > 60 % within 0.5 s) or a track
   stopping right after contact → "crash happened".
2. Then run the crash model on that 32-frame clip to label the type; alert
   confidence comes from the trigger, `crash_type` from the model.
3. Remove `accident_negative_class` from config and code.
4. Alternative: a separate yes/no crash model, if one becomes available.

### 5.5 Registration pattern (all classifiers)

```python
# core/pipeline.py — _build() method
self.runner.register(UnauthAccessClassifier(cfg.schedules, cfg.thresholds))

self.runner.register(DogThreatClassifier(cfg.thresholds, fl_enabled=...))

# Model-based classifiers register only when enabled (see core/pipeline.py):
vio_cfg = cfg.extensions.get("classifiers", {}).get("violence", {})
if vio_cfg.get("enabled"):
    self.runner.register(ViolenceClassifier(cfg.thresholds, model_path=..., pose_model_path=..., ...))
# road_accident: same pattern

# A new classifier also needs: <prefix>_min_confidence / _global_cooldown_s in
# ThresholdConfig, its prefix in Deduplicator._PREFIX, and (if its name differs
# from the engine's Pipeline enum) an entry in AlertEngineClient._PIPELINE_NAME.
```

---

## 6. Federated Learning

### 6.1 Concept

Each camera node trains classifier heads locally on its own data. A central
server aggregates the updates (FedAvg). The backbone (YOLOv8 ONNX) stays
**frozen** — only lightweight classifier heads are federated.

### 6.2 Files to create

```
federated/
├── __init__.py       (exists, empty)
├── fl_client.py      Per-node local training + weight upload
└── fl_server.py      FedAvg aggregation server
```

### 6.3 Implementation approach

1. **`fl_client.py`**: After each confirmed alert, fine-tune the classifier
   head (a small MLP or logistic regression on top of embeddings) on the
   local alert data. Periodically send weight deltas to the server.
2. **`fl_server.py`**: FastAPI or gRPC server that receives weight updates
   from N clients, averages them (FedAvg), and pushes the updated weights
   back.
3. **Privacy:** Raw frames never leave the node — only model weight deltas
   are transmitted.

### 6.4 Libraries

- [Flower](https://flower.dev/) — production FL framework, handles FedAvg,
  communication, and client management out of the box
- Or roll your own with plain PyTorch + FastAPI if you want full control

---

## 7. Integration Map — How Everything Connects

```
                    ┌──────────────────────────────────────────────────┐
                    │              CONFIG LAYER                        │
                    │  cameras.yaml  schedules.yaml  thresholds.yaml   │
                    └──────────────┬───────────────────────────────────┘
                                   │
                    ┌──────────────▼───────────────────────────────────┐
                    │           PIPELINE (main.py)                     │
                    │                                                  │
                    │  ┌─────────┐  ┌──────────┐  ┌────────────────┐  │
                    │  │ Ingest  │→ │ Backbone │→ │ Classifiers    │  │
                    │  │ (RTSP)  │  │ (YOLOv8) │  │ • unauth ✅    │  │
                    │  └─────────┘  └──────────┘  │ • violence ❌  │  │
                    │                              │ • dog_atk  ❌  │  │
                    │                              │ • accident ❌  │  │
                    │                              └───────┬────────┘  │
                    │                                      │           │
                    │  ┌──────────┐  ┌──────────┐  ┌──────▼────────┐  │
                    │  │ Preview  │← │ Dedup    │← │ Alert         │  │
                    │  │ (OpenCV) │  │          │  │ Candidates    │  │
                    │  └──────────┘  └────┬─────┘  └───────────────┘  │
                    │                     │                            │
                    │              ┌──────▼──────┐                    │
                    │              │   Alerter   │                    │
                    │              └──────┬──────┘                    │
                    └─────────────────────┼────────────────────────────┘
                                          │
                    ┌─────────────────────▼────────────────────────────┐
                    │              OUTPUT SINKS                        │
                    │                                                  │
                    │  ✅ Log line      ✅ JSONL       ✅ Full JSON    │
                    │  ✅ Snapshot      ✅ Clip MP4                    │
                    │  ❌ Redis Stream  ❌ TimescaleDB  ❌ Qdrant      │
                    └─────────────────────┬────────────────────────────┘
                                          │ reads files / DB
                    ┌─────────────────────▼────────────────────────────┐
                    │           DASHBOARD                              │
                    │  ❌ FastAPI backend  (localhost:8000)             │
                    │  ❌ Next.js frontend (localhost:3000)             │
                    └──────────────────────────────────────────────────┘

                    ┌──────────────────────────────────────────────────┐
                    │           FEDERATED LEARNING (future)            │
                    │  ❌ fl_client.py    ❌ fl_server.py               │
                    └──────────────────────────────────────────────────┘

    ✅ = implemented     ❌ = not yet built
```

### Dependency order for implementation

```
1. FastAPI Dashboard (Phase 1)     ← no dependencies, reads existing files
2. Redis Stream                    ← needs Redis running (docker)
3. TimescaleDB                     ← needs TimescaleDB running (docker)
4. Dashboard Phase 2               ← needs TimescaleDB
5. Qdrant                          ← needs Qdrant running (docker)
6. Next.js Frontend                ← needs FastAPI backend
7. Violence / Dog / Accident       ← independent, can be done anytime
8. Federated Learning              ← needs classifiers to have trainable heads
```

### Docker for infrastructure services

```bash
# Start all three services with one command
docker compose up -d

# docker-compose.yml
services:
  redis:
    image: redis:7-alpine
    ports: ["6379:6379"]

  timescaledb:
    image: timescale/timescaledb:latest-pg16
    ports: ["5432:5432"]
    environment:
      POSTGRES_PASSWORD: zaiguard
      POSTGRES_DB: zaiguard

  qdrant:
    image: qdrant/qdrant:latest
    ports: ["6333:6333"]
```
