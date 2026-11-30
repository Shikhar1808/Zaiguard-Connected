# Remaining Work — ZaiGuard (Prototype + Alert Engine)

Single tracker for everything left to fix or build across both components.
Updated **30 Nov 2026**, after the full audit, fixes, and an end-to-end test
run: 53 prototype tests + 234 alert-engine tests passing, plus live
engine ↔ prototype runs.

Each item has **What**, **Where**, and **Done when**, so it can be picked up
directly. IDs (A1, B2, …) are stable — refer to them in commits and PRs.
Implementation sketches for larger features are in
`FUTURE_IMPLEMENTATION_GUIDE.md` (see the note in C1 about its snippet).

---

## ✅ Done (for reference)

| Area | Component | Notes |
|---|---|---|
| Edge | Multi-camera ingestion | RTSP / HTTP / webcam / file. A failed source shows NO INPUT and retries every 5 s; it is never replaced by another feed |
| Edge | YOLOv8 ONNX backbone + ByteTrack | GPU → CPU → PASSTHROUGH. Box scaling and NMS fixed and tested (`tests/test_backbone_postprocess.py`) |
| Edge | `unauth_access` classifier | Schedule + sliding window. Confidence = window ratio × detection score; real dwell time |
| Edge | `road_accident` classifier | `crash_type_model.onnx`, 32-frame clips — **labels unverified, see B1** |
| Edge | Deduplicator | Per-event-type confidence and cooldown; saves the annotated snapshot into `outputs/clips/YYYY-MM-DD/` |
| Edge | Alerter + Alert Engine client | JSONL / JSON / engine. One sender thread, `X-API-Key`, failed sends spooled to `outputs/alerts/unsent.jsonl` and resent |
| Edge | Preview, clips, storage cleanup | Clip written after `clip_post_s`; redraws only on change |
| Engine | 5-layer pipeline | Threshold gate → enrichment → Redis dedup (atomic SET NX) → exact rules → semantic (Qdrant) → tiering |
| Engine | Site-local time | Hour/day rules use the machine's time zone (or `SITE_UTC_OFFSET_MINUTES`) |
| Engine | API key | `POST /events`, `POST /feedback`, `PUT /config/reload` require `X-API-Key` when `API_KEY` is set |
| Engine | Feedback loop | Dismiss → hour-scoped rule + `alert_log` marked + outbox → Qdrant, using the description stored at alert time. Repeat dismiss is ignored |
| Engine | Docker image | CPU-only torch, model baked in, offline at runtime |
| Tools | MediaMTX RTSP simulator | `tools/mediamtx/` works (runOnInit + ffmpeg image) |

---

## A. Bugs found in testing — fix first

### A1. Duplicate config rows make thresholds unpredictable — 🔴 High
- **What:** The live DB has 10 overlapping `time_multiplier_config` rows (seed has 5; ids 6–10 are extra, e.g. hour 2 ×0.70 *and* ×0.85) and duplicated `tier_config` rows (ids 18–29 repeat 1–17). `config/thresholds.py` loads time multipliers with no `ORDER BY`, and `get_time_multiplier()` returns the first match, so the multiplier depends on Postgres row order.
- **Where:** `ZAIgaurd-alert-engine/config/thresholds.py` (`_reload`, `get_time_multiplier`); `db/init/02_seed_data.sql` (the `tier_config` inserts have no unique key or `ON CONFLICT`).
- **Done when:** loading is deterministic (`ORDER BY id`); the extra rows are removed after checking where they came from; `tier_config` has a unique `(pipeline, min_confidence)` constraint; a test shows overlapping windows resolve the same way every time.

### A2. Resent (spooled) alerts suppress fresh live alerts — 🔴 High
- **What:** After the engine comes back, the edge replays spooled alerts. The engine's Redis dedup works on *arrival* time, so an old replayed alert opens a new incident and the real live alert that follows is dropped as a duplicate (seen in testing: a live alert at 21:16:31 was dropped behind a replay from 21:15:23).
- **Where:** `Zaiguard-Prototype/postproc/alert_engine_client.py` (`_deliver`, `_flush_spool`); `ZAIgaurd-alert-engine/layers/dedup.py`.
- **Done when:** a replayed event older than the dedup TTL can't block newer live events (e.g. the engine skips Layer 3 for events whose `timestamp` is older than the TTL but still writes them to `alert_log`); a test covers the "engine down → spool → restart → live alert" sequence.

### A3. `--config` outside the repo loses the API key — 🟡 Medium
- **What:** `.env` is only searched in the config dir and its parent, so a config dir elsewhere gets an empty `ALERT_ENGINE_API_KEY`, and every send gets 401 and is spooled.
- **Where:** `Zaiguard-Prototype/core/config_loader.py` (`_load_env_file`).
- **Done when:** the project-root `.env` (next to `main.py`) is also loaded, and startup logs a warning when the engine is enabled but no API key is set.

### A4. Engine tests leave rows in the live DB — 🟠 Low
- **What:** After the suite, processed `outbox` rows remain whose `alert_id`s aren't in `alert_log`.
- **Where:** `ZAIgaurd-alert-engine/tests/test_feedback.py` cleanup helpers (they delete by `payload->>'camera_id'`; some tests' rows don't match).
- **Done when:** a full test run leaves `outbox`, `alert_log` and `suppression_rules` as it found them.

### A5. Frames dropped under load with both classifiers — 🟡 Medium
- **What:** About 30 s into a run with `unauth_access` + `road_accident`, the log repeats `sampled_frames full — dropped`. Crash inference takes ~240 ms on CPU (up to 4 s under load) and blocks the single classifier thread.
- **Where:** `inference/classifier_runner.py`, `classifiers/road_accident.py`.
- **Done when:** crash inference runs off the classifier thread (its own worker, or a larger stride when queues are full), and a 4-camera run shows no sustained drops.

### A6. Machine environment: broken `CURL_CA_BUNDLE` — 🟡 Medium (setup, not code)
- **What:** This Windows machine has `CURL_CA_BUNDLE` pointing to a missing PostgreSQL cert file. It breaks HTTPS in Python `requests`, so the sentence model can't load and semantic suppression (Layer 4B) is silently off. Tests and live runs only work with `env -u CURL_CA_BUNDLE`.
- **Where:** Windows system environment variables.
- **Done when:** the variable is removed or fixed, and the README setup section mentions the symptom.

### A7. `GET /config` is readable without a key — ⚪ Decide
- **What:** All thresholds and suppression settings are visible to anyone on the network. Possibly intended for the dashboard.
- **Done when:** decided; if not intended, add `require_api_key` to `GET /config`.

---

## B. Gaps inside built features

### B1. Crash model is not validated — 🔴 High
- **What:** Class names are unknown (placeholders `crash_type_1…4` in `thresholds.yaml`), and "index 0 = no crash" is unproven. Results on real footage (Mixkit clips, 5 fps, 32-frame windows):

  | Clip | Content | Mean / max crash prob | Fires? |
  |---|---|---|---|
  | 47109 | tunnel crash, aftermath | 0.33 / 0.47 | No |
  | 48748 | burnt wreck, ground level | 0.14 / 0.18 | No |
  | 49147 | overturned truck, aftermath | 0.67 / 0.68 | Yes |
  | 49233 | aerial highway crash, aftermath | 0.64 / 0.69 | Yes |
  | 49234 | aerial wrecked car | 0.75 / 0.77 | Yes |
  | 1599 | normal street traffic | 0.20 / 0.24 | No |
  | 2034 | **normal aerial traffic (drone)** | 0.65 / 0.77 | **Yes — false alarm** |
  | 4251 | normal busy avenue | 0.41 / 0.42 | No |
  | 4401 | crowd at a junction | 0.02 / 0.03 | No |

  What separates high from low scores is mostly **aerial viewpoint** (class 4), not crashes. None of the crash clips shows the impact itself.
- **Where:** `config/thresholds.yaml` (`accident_class_labels`, `accident_negative_class`, `accident_score`); `classifiers/road_accident.py`.
- **Done when:** real class names and training preprocessing are confirmed from whoever trained the model; tested on clips that show the impact, from the camera angle we'll actually use; the threshold is set from those results; the 2034-style aerial false alarm is understood.

### B2. Clips only exist when the preview window runs — 🟡 Medium
- **What:** Headless mode (`--no-preview`) saves snapshots but no clips. `clip_path` never reaches the JSONL or the engine, because the clip is written after the alert is sent.
- **Where:** `postproc/preview.py` (clip buffer lives here), `postproc/deduplicator.py`, `postproc/alerter.py`.
- **Done when:** clip buffering and saving live in a thread that runs headless too, and `clip_path` (or a follow-up update) reaches the engine.

### B3. Schedules ignore day of week — 🟡 Medium
- **What:** `schedules.yaml` only has hour windows, so weekends can't be treated differently.
- **Where:** `core/config_loader.py` (`TimeWindow`, `CameraSchedule`), `classifiers/unauth_access.py`.
- **Done when:** windows accept an optional `days: [mon, …]`, and the tests cover a weekday vs. weekend case.

### B4. Suppression rules can't cross midnight — 🟠 Low
- **What:** Rules require `hour_start <= hour_end`, so 22:00–06:00 is impossible.
- **Where:** `ZAIgaurd-alert-engine/models/schemas.py` (`SuppressionRule` validator), `layers/suppression/exact_rules.py` (SQL).
- **Done when:** wrap-around windows are accepted and matched, with a test.

### B5. Fixed UTC offset, no daylight saving — ⚪ Only if deployed outside India
- **What:** `SITE_UTC_OFFSET_MINUTES` is a fixed offset (marked `shortcut:` in code).
- **Where:** `ZAIgaurd-alert-engine/config/settings.py` (`to_site_time`).
- **Done when:** it uses `zoneinfo.ZoneInfo` with the `tzdata` package added to requirements.

### B6. Real camera + threshold tuning — 🔴 High (before demo)
- **What:** Nothing has run against a physical IP camera; `unauth_*` and `accident_*` thresholds are untuned defaults.
- **Where:** `config/cameras.yaml`, `config/thresholds.yaml`. `tools/stream_test.py` checks a stream first.
- **Done when:** a real RTSP camera runs for an hour; false alarms are counted from `outputs/alerts/alert_log.jsonl`; thresholds are adjusted (raise `unauth_score` / `unauth_min_frames` if noisy, lower if intrusions are missed).

### B7. Missing tests — 🟠 Low
- **What:** No tests for the Alerter (JSONL/JSON sinks) or for the whole edge pipeline wiring.
- **Where:** new `tests/test_alerter.py`, `tests/test_pipeline.py`.
- **Done when:** the alerter test checks one alert produces the JSONL line, JSON file and engine send; the pipeline test runs a fake camera → alert end to end with a mocked model.

### B8. Docs point to a missing `docs/PIPELINE_CONTRACT.md` — 🟠 Low
- **What:** `README.md` (lines 11, 256, 267, 288) and `FUTURE_IMPLEMENTATION_GUIDE.md` (lines 5, 724) send classifier authors to a contract doc that doesn't exist.
- **Done when:** the contract is written (packet schemas, `AlertCandidate` fields, threshold-engine pattern, registration via `.get(...)`, PR checklist) — best done alongside C1 — or the references are removed.

---

## C. Not built yet

### C1. Dog attack classifier — 🟡 Medium
- **What exists:**
  - The engine side is ready: the `dog_attack` pipeline enum, threshold 0.68, tiers HIGH ≥ 0.80 / MEDIUM ≥ 0.68, similarity 0.85, and tests.
  - On the edge, YOLO detects `dog` (COCO 16) and ByteTrack tracks it.
  - `BaseClassifier.iou()` exists but nothing calls it.
- **What's missing:**
  1. `classifiers/dog_attack.py`. It needs to:
     - keep a per-track position history (centroid + time) to get speed;
     - for each dog–person pair, compute overlap (IoU) and centre distance ÷ person box height (so it works at any camera distance), plus whether the dog is moving *toward* the person;
     - turn those into a score per frame, then use the same 5-of-7 sliding window and cooldowns as `unauth_access`;
     - emit `event_type="dog_attack"` with `extra={"dog_id", "human_id", "proximity", "dog_speed"}`.
  2. Registration in `core/pipeline.py` using `.get(...)`. The snippet in `FUTURE_IMPLEMENTATION_GUIDE.md` §5.5 uses `cfg.extensions["classifiers"]["dog_attack"]`, which now raises KeyError — fix the guide too.
  3. `dog_*` settings in `thresholds.yaml`, a per-type entry in `Deduplicator._PREFIX`, and tests.
- **Known limit:** proximity can't tell play from attack — expect false alarms until a pose or behaviour model is added.

### C2. Speed and motion fields are always 0 — 🟡 Medium (needed by C1)
- **What:** `SceneFeatures.mean_speed_px_per_s` and `frame_motion_score` are never set, but are sent to the engine and the JSONL as `0.0`. `FrameSampler` already computes the motion score, then discards it.
- **Where:** `inference/backbone.py` (`_build_scene`), `ingestion/frame_sampler.py`, `core/packets.py` (`FramePacket`).
- **Done when:** both fields carry real values (or are removed), with a test.

### C3. Violence classifier — 🟠 Low
- **What:** Nothing exists (no `ViolenceMeta` stub either, despite older notes). Needs motion energy (optical flow or pose), interaction between nearby person tracks, and the standard threshold pattern. The engine already accepts `violence`.
- **Where:** new `classifiers/violence.py`.

### C4. Web dashboard — 🟡 Medium
- **What:** No code (`Zaiguard-Prototype/dashboard/` is an empty package). Planned: FastAPI backend (`/api/alerts`, `/api/alerts/{id}`, `/api/cameras`, `/api/clips/{file}`, `WS /ws/alerts`) and a Next.js frontend (overview, alert list/detail, camera matrix, clip player, Dismiss/Confirm buttons calling the engine's `POST /feedback` with the API key).
- **Where:** `FUTURE_IMPLEMENTATION_GUIDE.md` §2–3; diagrams 5 and 7 in `ARCHITECTURE_DIAGRAMS.md`.
- **Done when:** an operator can see live alerts, play the clip, and dismiss/confirm from the browser.

### C5. Live alert feed (engine → dashboard) — 🟡 Medium (needed by C4)
- **What:** Layer 5 only writes to `alert_log`; nothing publishes alerts, so a dashboard would have to poll.
- **Where:** `ZAIgaurd-alert-engine/pipeline.py` (after `_write_alert_log`).
- **Done when:** each emitted alert is `XADD`ed to a Redis stream (e.g. `alerts`) that the dashboard backend reads for `/ws/alerts`.

### C6. Automatic rule promotion — 🟠 Low
- **What:** Turn a pattern dismissed 5+ times into a permanent rule automatically. The DB allows `source='auto_promoted'`, but no job writes it (the empty `scripts/auto_promote.py` was deleted).
- **Where:** new background task in `main.py` (like the outbox worker) or a script; reads `alert_log` where `operator_action='dismissed'`, groups by camera + pipeline + hour.
- **Done when:** 5 dismissals of the same camera/pipeline/hour create one permanent `auto_promoted` rule, with a test.

### C7. `confirmed_alerts` vector collection — 🟠 Low
- **What:** Only the setting exists. Planned: store embeddings of operator-*confirmed* alerts, and before semantic suppression check whether the alert looks more like a confirmed real incident than a dismissed one; if so, don't suppress.
- **Where:** `layers/suppression/semantic.py` (`ensure_qdrant_collections`, `run_semantic_suppression_check`), `feedback/handler.py` (`_handle_confirm` → outbox row).
- **Done when:** confirm writes a vector via the outbox, and an alert closer to a confirmed one than a dismissed one is not suppressed (test).

### C8. Federated learning — ⚪ In progress
- **What:** `FL-Project/` has a work-in-progress Flower demo (`client_app.py`, `server_app.py`, `run_demo.py`) training a false-alarm filter head across simulated sites. It is uncommitted and has not been reviewed or connected to the live pipeline. `Zaiguard-Prototype/federated/` is still an empty package.
- **Done when:** decided whether the FL head plugs into the edge (filtering alerts before sending) or stays a standalone demo, and it is reviewed and committed.

### C9. Edge storage adapters — ⚪ Probably drop
- **What:** `storage/timescaledb.py`, `storage/qdrant.py`, `storage/redis_stream.py` were planned for the edge, but the Alert Engine now does all central storage. `Zaiguard-Prototype/storage/` is an empty package.
- **Done when:** confirmed unneeded and the empty `storage/` package is deleted (or a concrete need is written down).

### C10. Remote cameras over Tailscale / WireGuard — ⚪ Future
- **What:** Shown in diagram 1 only; no config or code.
- **Where:** `FUTURE_IMPLEMENTATION_GUIDE.md` §1.

---

## Suggested order

1. **A1, A2** — the engine can currently pick the wrong threshold and drop real alerts after an outage.
2. **A6** — fix the machine env var so semantic suppression actually runs here.
3. **B1, B6** — validate the crash model and tune on a real camera; this decides whether the demo is credible.
4. **A3, A5** — config and load robustness.
5. **C2 → C1** — speed/motion fields, then the dog attack classifier.
6. **C5 → C4** — live feed, then the dashboard.
7. **B2, B3, B7, C6, C7** — completeness.
8. **C3, C8, C9, C10, B4, B5, A4, A7** — as time allows or as decided.
