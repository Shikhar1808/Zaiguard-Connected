# 🛡️ ZaiGuard — Complete Integrated Architecture & Block Diagrams

> **System Overview:** ZaiGuard is an end-to-end, multi-layer AI-powered surveillance and event filtering ecosystem. It bridges Edge Analytics Nodes (multi-camera ingestion, YOLOv8 object detection, ByteTrack tracking, multi-classifier event detection, and edge deduplication) with a Central Middleware Alert Engine (5-layer filtering, sensitivity control, Redis burst suppression, Postgres rule filtering, Qdrant semantic vector search, and alert tiering), backed by a Web Dashboard and a Federated Learning loop.

> **Build status (Nov 2026):** Edge node and alert engine are implemented. Anything labelled **(planned)** — the web dashboard, the Redis alert stream, auto-promotion of rules, and the `confirmed_alerts` collection — is not built yet. violence, dog_attack and a federated-learning feature buffer were added after this note; road_accident is off until it gets a crash trigger.

---

## 📐 Table of Diagrams

1. [High-Level System Ecosystem Diagram (C4 Level 1 & 2)](#1-high-level-system-ecosystem-diagram)
2. [Edge Processing Node Pipeline Architecture (`Zaiguard-Prototype`)](#2-edge-processing-node-pipeline-architecture)
3. [Central 5-Layer Middleware Alert Engine (`ZAIgaurd-alert-engine`)](#3-central-5-layer-middleware-alert-engine)
4. [Storage Infrastructure & Feedback Loop Architecture](#4-storage-infrastructure--feedback-loop-architecture)
5. [Web Dashboard & Operator Interaction Architecture](#5-web-dashboard--operator-interaction-architecture-planned)
6. [Federated Learning & Distributed Weight Aggregation](#6-federated-learning--distributed-weight-aggregation-planned)
7. [End-to-End Detection to Resolution Sequence Diagram](#7-end-to-end-detection-to-resolution-sequence-diagram)

---

## 1. High-Level System Ecosystem Diagram

This diagram maps the high-level architecture across IP cameras, edge nodes, central middleware, storage engines, dashboard UI, and federated learning.

```mermaid
%%{init: {
  'theme': 'base',
  'themeVariables': {
    'background': 'transparent',
    'mainBkg': 'transparent',
    'nodeBkg': 'transparent',
    'clusterBkg': 'transparent',
    'clusterBorderColor': '#38bdf8',
    'primaryColor': 'transparent',
    'primaryTextColor': '#ffffff',
    'primaryBorderColor': '#38bdf8',
    'lineColor': '#38bdf8',
    'edgeLabelBackground': 'transparent',
    'fontFamily': 'system-ui, sans-serif'
  }
}}%%
flowchart TD
    subgraph CAM["📷 Camera Ingestion Layer"]
        C1["RTSP IP Camera (LAN)"]
        C2["Remote IP Camera (WAN)"]
        C3["USB Webcam / Video File"]
    end

    subgraph EDGE["🖥️ Edge Analytics Node (Zaiguard-Prototype)"]
        ING["Source Resolver & Ingestion"]
        YOLO["YOLOv8 ONNX Backbone"]
        TRACK["ByteTrack Object Tracker"]
        CLS["Multi-Event Classifiers"]
        DEDUP["Edge Deduplicator"]
        CLIENT["Async Alert Client"]
        FL_C["FL Client (planned)"]
    end

    subgraph NET["🌐 Transport & Network Bridge"]
        HTTPS["REST API (POST /events, X-API-Key)"]
        TUNNEL["Tailscale / WireGuard Tunnel"]
    end

    subgraph MID["🛡️ Central Alert Middleware (ZAIgaurd-alert-engine)"]
        API["FastAPI REST Ingest"]
        L1["L1: Sensitivity Gate"]
        L2["L2: Metadata Enrichment"]
        L3["L3: Redis Burst Dedup"]
        L4["L4: Postgres & Qdrant Suppression"]
        L5["L5: Alert Tiering & Dispatch"]
    end

    subgraph DB["🗄️ Storage & Vector Infrastructure"]
        REDIS[("Redis Cache<br/>• Dedup Keys<br/>• Event Stream (planned)")]
        PG[("PostgreSQL / TimescaleDB<br/>• alert_log Hypertable<br/>• suppression_rules")]
        QDRANT[("Qdrant Vector DB<br/>• dismissed_alerts (384-d)")]
    end

    subgraph DASH["📊 Web Dashboard & UI (planned)"]
        DASH_BE["FastAPI Dashboard Server"]
        WS["WebSocket Stream (/ws/alerts)"]
        NEXT_UI["Next.js Frontend UI"]
        USER["👤 Security Operator"]
    end

    subgraph FL["🤖 Federated Learning System (planned)"]
        FL_S["FedAvg Aggregation Server"]
    end

    %% Links
    C1 --> ING
    C2 -->|via Tailscale| TUNNEL --> ING
    C3 --> ING

    ING --> YOLO --> TRACK --> CLS --> DEDUP --> CLIENT
    CLIENT -->|RawDetectionEvent| HTTPS --> API

    API --> L1 --> L2 --> L3 --> L4 --> L5

    L3 <-->|In-Memory TTL| REDIS
    L4 <-->|Exact Rules| PG
    L4 <-->|Vector ANN Search| QDRANT

    L5 -->|Persist Alert| PG
    L5 -.->|Publish Event (planned)| REDIS

    REDIS -->|Stream Push| DASH_BE
    DASH_BE -->|WebSocket| WS --> NEXT_UI
    NEXT_UI <--> USER

    USER -->|Feedback: Dismiss / Confirm| DASH_BE
    DASH_BE -->|POST /feedback| API
    API -->|Hour-scoped rule + outbox| PG
    API -.->|Outbox worker: add vector| QDRANT

    EDGE -.->|Weights Delta| FL_C <--> FL_S
```

---

## 2. Edge Processing Node Pipeline Architecture

Detailed breakdown of thread execution, inference, embedding generation, deduplication, and local storage inside `Zaiguard-Prototype`.

```mermaid
%%{init: {
  'theme': 'base',
  'themeVariables': {
    'background': 'transparent',
    'mainBkg': 'transparent',
    'nodeBkg': 'transparent',
    'clusterBkg': 'transparent',
    'clusterBorderColor': '#38bdf8',
    'primaryColor': 'transparent',
    'primaryTextColor': '#ffffff',
    'primaryBorderColor': '#38bdf8',
    'lineColor': '#0284c7',
    'edgeLabelBackground': 'transparent',
    'fontFamily': 'system-ui, sans-serif'
  }
}}%%
flowchart LR
    subgraph INGEST["1. Camera Ingestion Thread"]
        CAM_CFG["config/cameras.yaml"]
        RESOLVER["Source Resolver"]
        FALLBACK["Configured source only<br/>(device / RTSP / HTTP / file)<br/>retry every 5 s, never a substitute feed"]
        NO_INP["NO INPUT Renderer"]
    end

    subgraph INFER["2. Vision & Tracking Thread"]
        ONNX_MODEL["YOLOv8 ONNX Backbone<br/>(GPU / CPU Fallback)"]
        BYTE["ByteTrack Tracker"]
        EMBED["Feature Embedder<br/>• 6-d Spatial<br/>• 4-d Temporal"]
    end

    subgraph CLASSIFY["3. Classifier Pipeline"]
        UNAUTH["unauth_access<br/>(schedules.yaml)"]
        VIOLENCE["violence<br/>(yolo11s-pose → 10 features<br/>× 32 frames → GRU, own worker thread)"]
        DOG["dog_attack<br/>(dog_threat.py: acceleration,<br/>thrashing, overlap)"]
        ACCIDENT["road_accident<br/>(crash_type_model.onnx,<br/>32-frame clip ResNet18)"]
    end

    subgraph POST["4. Edge Postproc & Sinks"]
        GATE["Two-Gate Deduplicator<br/>(per-type Confidence + Cooldown)<br/>+ alert snapshot JPEG"]
        CONF_ALERT["ConfirmedAlert Object"]
        HTTP_OUT["AlertEngineClient<br/>(background sender,<br/>unsent.jsonl spool + retry)"]
        PREVIEW["Live OpenCV Preview"]
        LOCAL_LOG["Local Storage Sinks<br/>• MP4 Clips & Snapshot JPEGs<br/>• alert_log.jsonl"]
    end

    %% Flow
    CAM_CFG --> RESOLVER --> FALLBACK
    FALLBACK -->|Valid Feed| ONNX_MODEL
    FALLBACK -->|Failed Feed| NO_INP --> PREVIEW

    ONNX_MODEL --> BYTE --> EMBED
    BYTE --> UNAUTH & VIOLENCE & DOG & ACCIDENT

    UNAUTH & VIOLENCE & DOG & ACCIDENT --> GATE
    EMBED --> CONF_ALERT
    GATE --> CONF_ALERT

    CONF_ALERT --> HTTP_OUT
    CONF_ALERT --> PREVIEW
    CONF_ALERT --> LOCAL_LOG
```

---

## 3. Central 5-Layer Middleware Alert Engine

Precise funnel diagram showing how raw detection events flow through the 5 filtering layers inside `ZAIgaurd-alert-engine`.

```mermaid
%%{init: {
  'theme': 'base',
  'themeVariables': {
    'background': 'transparent',
    'mainBkg': 'transparent',
    'nodeBkg': 'transparent',
    'clusterBkg': 'transparent',
    'clusterBorderColor': '#38bdf8',
    'primaryColor': 'transparent',
    'primaryTextColor': '#ffffff',
    'primaryBorderColor': '#38bdf8',
    'lineColor': '#38bdf8',
    'edgeLabelBackground': 'transparent',
    'fontFamily': 'system-ui, sans-serif'
  }
}}%%
flowchart TD
    IN["RawDetectionEvent (POST /events)"]

    subgraph L1_GATE["Layer 1: Sensitivity Gate"]
        FORMULA["Effective Threshold = Base Threshold × Time Multiplier × Zone Multiplier"]
        CHECK_L1{"Confidence ≥ Effective Threshold?"}
    end

    subgraph L2_ENRICH["Layer 2: Event Enrichment"]
        ENRICH["Assemble AlertEvent Object<br/>• Deterministic SHA-256 alert_id<br/>• Hour/Day in site-local time"]
    end

    subgraph L3_DEDUP["Layer 3: Redis Burst Deduplication"]
        KEY["Dedup Key: camera_id:zone_id:event_type"]
        CHECK_REDIS{"Redis Key Exists?<br/>(atomic SET NX)"}
        CHECK_SPIKE{"New Conf - Stored Conf ≥ escalation_delta?<br/>(0.15 seeded)"}
        SET_TTL["Set Redis Key with Event TTL"]
    end

    subgraph L4_SUPPRESS["Layer 4: False-Positive Suppression Gate"]
        subgraph L4A["Layer 4A: Exact Rule Matching"]
            QUERY_PG["Query suppression_rules (B-tree Index)"]
            CHECK_RULE{"Matching Active Rule Found?"}
        end

        subgraph L4B["Layer 4B: Semantic Vector Search"]
            GEN_TXT["Build Event Description Text"]
            EMBED_VEC["MiniLM-L6-v2 384-d Encoder (~4ms)"]
            QDRANT_SEARCH["Qdrant HNSW Cosine Search (dismissed_alerts)"]
            CHECK_SIM{"Cosine Similarity ≥ Threshold?"}
        end
    end

    subgraph L5_DISPATCH["Layer 5: Tiering & Persistence"]
        TIER["Assign Severity Tier (CRITICAL / HIGH / MEDIUM / LOW)"]
        SAVE_PG["Persist to PostgreSQL alert_log"]
        PUB_STREAM["Publish to Redis Event Stream (planned)"]
    end

    DROP["❌ DROP EVENT (Log Suppression Reason)"]

    %% Flow logic
    IN --> FORMULA --> CHECK_L1
    CHECK_L1 -- No --> DROP
    CHECK_L1 -- Yes --> ENRICH --> KEY --> CHECK_REDIS

    CHECK_REDIS -- Yes --> CHECK_SPIKE
    CHECK_SPIKE -- No (Duplicate) --> DROP
    CHECK_SPIKE -- Yes (Escalation) --> SET_TTL
    CHECK_REDIS -- No (New Incident) --> SET_TTL

    SET_TTL --> QUERY_PG --> CHECK_RULE
    CHECK_RULE -- Yes (Rule Match) --> DROP
    CHECK_RULE -- No --> GEN_TXT

    GEN_TXT --> EMBED_VEC --> QDRANT_SEARCH --> CHECK_SIM
    CHECK_SIM -- Yes (Semantic Match) --> DROP
    CHECK_SIM -- No --> TIER

    TIER --> SAVE_PG & PUB_STREAM
```

---

## 4. Storage Infrastructure & Feedback Loop Architecture

Diagram illustrating the multi-tiered persistence layer and the operator feedback loop handling rule promotion and vector embeddings.

```mermaid
%%{init: {
  'theme': 'base',
  'themeVariables': {
    'background': 'transparent',
    'mainBkg': 'transparent',
    'nodeBkg': 'transparent',
    'clusterBkg': 'transparent',
    'clusterBorderColor': '#38bdf8',
    'primaryColor': 'transparent',
    'primaryTextColor': '#ffffff',
    'primaryBorderColor': '#38bdf8',
    'lineColor': '#0284c7',
    'edgeLabelBackground': 'transparent',
    'fontFamily': 'system-ui, sans-serif'
  }
}}%%
flowchart TD
    subgraph STORES["🗄️ Database & Cache Infrastructure"]
        subgraph REDIS_BOX["Redis (In-Memory RAM)"]
            R_KEYS["TTL Dedup Keys"]
            R_PUB["Pub/Sub Event Stream (planned)"]
        end

        subgraph PG_BOX["PostgreSQL / TimescaleDB (Disk)"]
            PG_LOG["alert_log Hypertable"]
            PG_RULES["suppression_rules Table"]
            PG_OUTBOX["outbox Table"]
        end

        subgraph QDRANT_BOX["Qdrant Vector Database (Vector Index)"]
            Q_DISMISS["dismissed_alerts Collection (384-d HNSW)"]
            Q_CONFIRM["confirmed_alerts Collection (planned)"]
        end
    end

    subgraph LOOP["🔄 Operator Feedback Loop"]
        UI_ACTION["Operator UI Action"]
        ACT_DISMISS["Action: 'Dismiss / False Positive'"]
        ACT_CONFIRM["Action: 'Confirm / Real Incident'"]

        FEEDBACK_SVC["Feedback Processing Handler"]
        WORKER["Async Outbox Worker"]
        PROMOTION["Background Job: Auto-Promote Rules (planned)"]
    end

    %% Flows
    UI_ACTION --> ACT_DISMISS & ACT_CONFIRM
    ACT_DISMISS & ACT_CONFIRM --> FEEDBACK_SVC

    FEEDBACK_SVC -->|1. Insert hour-scoped Rule & Outbox Record| PG_RULES & PG_OUTBOX
    FEEDBACK_SVC -->|Mark dismissed| PG_LOG
    PG_OUTBOX --> WORKER -->|2. Embed & Upsert Vector| Q_DISMISS

    FEEDBACK_SVC -->|Update Status = CONFIRMED| PG_LOG
    FEEDBACK_SVC -->|Clear Lock Key| R_KEYS

    PG_LOG -.-> PROMOTION -.->|Auto-Promote| PG_RULES
```

---

## 5. Web Dashboard & Operator Interaction Architecture (planned)

Clean component layout showing FastAPI dashboard endpoints interacting with Next.js UI views and real-time WebSockets.

```mermaid
%%{init: {
  'theme': 'base',
  'themeVariables': {
    'background': 'transparent',
    'mainBkg': 'transparent',
    'nodeBkg': 'transparent',
    'clusterBkg': 'transparent',
    'clusterBorderColor': '#38bdf8',
    'primaryColor': 'transparent',
    'primaryTextColor': '#ffffff',
    'primaryBorderColor': '#38bdf8',
    'lineColor': '#38bdf8',
    'edgeLabelBackground': 'transparent',
    'fontFamily': 'system-ui, sans-serif'
  }
}}%%
flowchart LR
    subgraph BE["⚡ FastAPI Dashboard Backend (Port 8000)"]
        EP_ALERTS["GET /api/alerts"]
        EP_DETAIL["GET /api/alerts/{id}"]
        EP_CAMERAS["GET /api/cameras"]
        EP_CLIPS["GET /api/clips/{file}"]
        EP_WS["WS /ws/alerts"]
        EP_FEEDBACK["POST /api/feedback"]
    end

    subgraph FE["💻 Next.js Frontend App (Port 3000)"]
        VIEW_MAIN["/ Overview Dashboard"]
        VIEW_LIST["/alerts Alert Directory"]
        VIEW_DETAIL["/alerts/[id] Detail View"]
        VIEW_CAMS["/cameras Camera Matrix"]
        VIEW_ANALYTICS["/analytics Heatmaps"]

        WS_CLIENT["WebSocket Listener"]
        VIDEO_PLAYER["HTML5 Clip Player"]
    end

    subgraph USER_ACT["👤 Operator Actions"]
        ACT_VIEW["Inspect Alert"]
        ACT_PLAY["Play Video Clip"]
        ACT_DISM["Click Dismiss"]
        ACT_CONF["Click Confirm"]
    end

    %% Connections
    EP_WS -->|WebSocket Event Push| WS_CLIENT --> VIEW_MAIN & VIEW_LIST

    VIEW_LIST -->|Fetch List| EP_ALERTS
    VIEW_DETAIL -->|Fetch Details| EP_DETAIL
    VIEW_CAMS -->|Fetch Status| EP_CAMERAS
    VIDEO_PLAYER -->|Stream MP4| EP_CLIPS

    USER_ACT --> ACT_VIEW --> ACT_PLAY --> VIDEO_PLAYER
    USER_ACT --> ACT_DISM & ACT_CONF
    ACT_DISM & ACT_CONF -->|POST Feedback| EP_FEEDBACK
```

---

## 6. Federated Learning & Distributed Weight Aggregation (planned)

Clean flowchart showing edge nodes fine-tuning local classifier heads while sharing weight deltas with the central FedAvg server.

```mermaid
%%{init: {
  'theme': 'base',
  'themeVariables': {
    'background': 'transparent',
    'mainBkg': 'transparent',
    'nodeBkg': 'transparent',
    'clusterBkg': 'transparent',
    'clusterBorderColor': '#38bdf8',
    'primaryColor': 'transparent',
    'primaryTextColor': '#ffffff',
    'primaryBorderColor': '#38bdf8',
    'lineColor': '#0284c7',
    'edgeLabelBackground': 'transparent',
    'fontFamily': 'system-ui, sans-serif'
  }
}}%%
flowchart TD
    subgraph N1["🖥️ Edge Node 1"]
        C1["Camera Feed 1"]
        Y1["Frozen YOLOv8 Backbone"]
        H1["Local Classifier Head"]
        FC1["fl_client.py"]
    end

    subgraph N2["🖥️ Edge Node 2"]
        C2["Camera Feed 2"]
        Y2["Frozen YOLOv8 Backbone"]
        H2["Local Classifier Head"]
        FC2["fl_client.py"]
    end

    subgraph FS["☁️ Central Federated Learning Server"]
        SERVER["fl_server.py"]
        FEDAVG["FedAvg Aggregator Engine<br/>W_global = ∑ (n_i / N) × W_i"]
        CKPT["Global Checkpoint Store"]
    end

    %% Flows
    C1 --> Y1 --> H1 -->|Local Training| FC1
    C2 --> Y2 --> H2 -->|Local Training| FC2

    FC1 -->|Push Delta ΔW1| SERVER
    FC2 -->|Push Delta ΔW2| SERVER

    SERVER --> FEDAVG --> CKPT
    CKPT -->|Broadcast Updated Weights W_global| FC1 & FC2

    FC1 -->|Update Head| H1
    FC2 -->|Update Head| H2
```

---

## 7. End-to-End Detection to Resolution Sequence Diagram

Sequence diagram detailing the exact step-by-step lifecycle of a detected event from camera feed to operator action.

```mermaid
sequenceDiagram
    autonumber
    actor Cam as 📷 IP Camera
    participant Edge as 🖥️ Zaiguard-Prototype (Edge)
    participant Mid as 🛡️ Alert Engine (Middleware)
    participant Redis as 🔴 Redis Cache
    participant PG as 🐘 PostgreSQL DB
    participant Qdrant as 🎯 Qdrant Vector DB
    participant UI as 📊 Next.js Dashboard
    actor User as 👤 Security Operator

    Note over Cam, Edge: Phase 1: Edge Detection & Ingestion
    Cam->>Edge: Capture RTSP Video Frame
    Edge->>Edge: YOLOv8 Detection & ByteTrack
    Edge->>Edge: Validate Time Schedule (Violation Detected)
    Edge->>Edge: Sliding Window Threshold Reached (≥60% of last 7 frames)

    Note over Edge, Mid: Phase 2: Async HTTP Dispatch
    Edge->>Mid: POST /events (RawDetectionEvent, X-API-Key)

    Note over Mid: Phase 3: 5-Layer Filtering Pipeline
    Mid->>Mid: Layer 1: Check Sensitivity (Conf ≥ Effective Threshold)
    Mid->>Mid: Layer 2: Enrich Metadata (AlertEvent)
    Mid->>Redis: Layer 3: SET dedup_key NX EX ttl
    alt Key Active & No Escalation
        Redis-->>Mid: Key Exists
        Mid->>Mid: Drop Event (Burst Suppressed)
    else Key Expired or Escalation Triggered
        Redis-->>Mid: Key Absent
        Mid->>Redis: SETEX dedup_key TTL (escalation only)
        Mid->>PG: Layer 4A: Query suppression_rules
        alt Rule Match Found
            PG-->>Mid: Active Rule Matches
            Mid->>Mid: Drop Event (Rule Suppressed)
        else No Rule Match
            PG-->>Mid: 0 Rules Matched
            Mid->>Mid: Layer 4B: Generate Sentence Vector (MiniLM)
            Mid->>Qdrant: ANN Cosine Search (dismissed_alerts)
            alt Similarity ≥ Threshold
                Qdrant-->>Mid: Similar Vector Found
                Mid->>Mid: Drop Event (Semantically Suppressed)
            else Similarity < Threshold
                Qdrant-->>Mid: No Similar Vector
                Mid->>Mid: Layer 5: Assign Severity Tier (HIGH)
                Mid->>PG: Persist to alert_log hypertable
                Mid-->>Redis: Publish to 'alerts' Stream (planned)
            end
        end
    end

    Note over Redis, User: Phase 4 (planned): Dashboard Notification & Resolution
    Redis->>UI: WebSocket Push Event
    UI->>User: Display Alert Banner + Sound Trigger
    User->>UI: View Alert & Play MP4 Clip
    User->>UI: Click "Dismiss"
    UI->>Mid: POST /feedback (action: dismiss, X-API-Key)
    Mid->>PG: Insert hour-scoped Suppression Rule, Outbox Record, mark alert dismissed
    Mid->>Qdrant: Outbox worker (≤5 s): embed stored description, upsert to dismissed_alerts
