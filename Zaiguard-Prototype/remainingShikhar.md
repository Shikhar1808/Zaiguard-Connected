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

## ⏭️ Next up — planned, not started (30 Nov 2026)

Changes agreed in design, waiting to be implemented. Do them in this order:
N1 → N4 → N2 → N5 → N3 (N4 is small and makes N1's numbers meaningful). Each one: run `.venv/Scripts/python -m pytest -q tests/` after (69 passing before).

### N1. Run the models on the GPU (RTX 3050) — 🔴 High
- **What:** The GPU sits at 0% because ONNX Runtime only sees the CPU (`ort.get_available_providers()` → `['AzureExecutionProvider', 'CPUExecutionProvider']`). Cause: `pyproject.toml` lists both `onnxruntime` (CPU) and `onnxruntime-gpu`. Both install into the same `onnxruntime/` folder, and the CPU wheel overwrote the GPU one's core module. The CUDA 12 / cuDNN 9 DLLs it needs are also missing (torch here is the CPU build, so it can't supply them). `_build_session` then silently falls back to CPU.
- **Steps:**
  1. `pyproject.toml`: delete `"onnxruntime>=1.17"`, change `"onnxruntime-gpu>=1.24.3"` → `"onnxruntime-gpu[cuda,cudnn]>=1.24.3"` (pulls NVIDIA's CUDA/cuDNN as pip wheels — no system CUDA install).
  2. Reinstall (`uv run` is broken on this machine, so target the venv directly):
     `uv pip uninstall --python .venv/Scripts/python onnxruntime onnxruntime-gpu` then
     `uv pip install --python .venv/Scripts/python "onnxruntime-gpu[cuda,cudnn]>=1.24.3"`.
  3. `inference/backbone.py` `_build_session`: call `ort.preload_dlls()` (guarded with `hasattr`) before creating the CUDA session, and log `sess.get_providers()[0]` so a CPU fallback is visible in the log.
  4. Verify: `CUDAExecutionProvider` is listed; time yolov8n, yolo11s-pose (640), GRU on GPU vs CPU (CPU baseline: pose 100 ms @640, 51 @480, 34 @384; GRU 6 ms).
- **Stays on CPU (fine):** video decode, motion gate, ByteTrack, feature maths, preview drawing.
- **Done when:** the app log shows CUDA for every model session, pose runs in ~10 ms, and violence keeps up at 25 fps without "frames dropped" warnings.
- **Don't do while** a CPU benchmark / test run is in progress — swapping ONNX Runtime breaks it.

### N2. Backbone feeds BGR instead of RGB — 🔴 High (hurts every classifier)
- **What:** OpenCV frames are BGR; YOLOv8n was trained on RGB. `inference/backbone.py` `_preprocess` never converts (the only `cvtColor` in the pipeline is the grayscale motion gate). Measured on the violence sample videos: persons found in 0% of `nonviolence.mp4` frames as BGR vs 93% as RGB; 33% vs 59% on `violence.mp4`. Fewer persons → fewer unauth / dog / violence detections (violence only runs pose when the backbone sees a person).
- **Fix (1 line):** in `_preprocess`: `resized = cv2.cvtColor(cv2.resize(frame, size), cv2.COLOR_BGR2RGB)`. Add a test that a red-only frame reaches the model as channel 0.
- **Later, optional:** `_preprocess` also stretches the frame instead of letterboxing (ultralytics pads with grey 114). Measure after the colour fix before changing it.
- **Done when:** re-run of the 3 sample videos shows the higher person-detection rates above, and `nonviolence.mp4` is re-checked for false violence alerts (the upstream repo itself alerts on it at full frame rate). Test scripts to re-use: `run_compare.py` / `analyze.py` (were in the session scratchpad — copy them out first if wanted; scratch is cleared on reboot).

### N4. ONNX Runtime sessions fight over CPU threads — 🔴 High
- **What:** Every session (`_build_session` in `inference/backbone.py`) uses default `SessionOptions`, so the backbone, pose and GRU sessions each start a full-size spinning thread pool. Measured: pose+GRU p50 **511 ms** in one process with the backbone, **71 ms** with `session.intra_op.allow_spinning = "0"`. In the live run this made the violence worker fall ~4 s behind real time and drop frames — and dropped frames inflate the velocity features (see N2/C3).
- **Fix:** in `_build_session`, `so = ort.SessionOptions(); so.add_session_config_entry("session.intra_op.allow_spinning", "0")`, optionally cap `so.intra_op_num_threads` (e.g. 4), and pass `sess_options=so` to both the CUDA and CPU constructors. Still worth doing after N1 (CPU fallback path).
- **Done when:** `ViolenceClassifier.process()` p50 on CPU at 640 px drops to ~100 ms, and a 45 s live run on `violence.mp4` has no "frames dropped" warning.

### N5. Violence alert can fire with nobody in it — 🟡 Medium
- **What:** `classifiers/violence.py` (`process`) fires on the window history alone. If the current frame has no matched person, the alert has `involved_ids=[]` and a full-frame bbox — seen both offline and live on `violence.mp4` (p=0.70, people=0).
- **Fix:** only fire when the current frame has ≥1 matched person (keep the window history, just wait for a frame with people); test it.
- **Done when:** no violence alert has empty `involved_ids`.

### N3. Choose detections per camera (`detect:` in `cameras.yaml`) — 🟡 Medium (demo)
- **What:** Today each classifier picks cameras differently: unauth = cameras in `schedules.yaml` (all entries are commented out, so unauth fires nowhere), violence / road_accident = `extensions.classifiers.<name>.cameras`, dog_attack = always every camera. Goal for the demo: swap e.g. "unauth on cam 2, dog on cam 1" by editing one list.
- **Design:**
  ```yaml
  cameras:
    - camera_id: cam_01
      detect: [dog_attack]
    - camera_id: phone_01
      detect: [unauth_access, violence]
  ```
  - `detect` missing → camera runs every enabled classifier (old configs keep working). `detect: []` → preview only.
  - Allowed names: `unauth_access`, `dog_attack`, `violence`, `road_accident`. Typo → startup error (Pydantic validator on `CameraConfig`).
  - A camera that lists `unauth_access` but has no `schedules.yaml` entry → **always restricted** (any person alerts). A schedule entry, if present, wins.
  - `extensions.classifiers.<name>.enabled` still decides whether the model loads; `detect:` decides where it runs. Listed-but-disabled → skipped with a warning.
- **Steps:**
  1. `core/config_loader.py`: `CameraConfig.detect: list[str] | None = None` + validator; drop `"cameras": []` from the extensions default.
  2. `inference/classifier_runner.py`: take `detect: dict[camera_id, set[str] | None]`; in the loop skip `clf` when the camera's set is not None and `clf.event_type` isn't in it.
  3. `core/pipeline.py`: build that map from `cfg.cameras`, pass it to the runner; add `CameraSchedule(camera_id, restricted=True, allowed=[])` for cameras that list unauth without a schedule.
  4. Remove the per-classifier camera filter: `self.cameras` in `classifiers/violence.py` and `classifiers/road_accident.py`, the `cameras:` keys in `config/thresholds.yaml`, and the `cameras=` args in `pipeline.py`.
  5. `config/cameras.yaml`: add commented `detect:` examples on each camera. Short note in `README.md`.
  6. Tests: routing (a `[dog_attack]` camera never reaches unauth), typo rejected, unauth-without-schedule fires, no `detect` = all.
- **Not included:** changing cameras while running (restart instead), per-camera thresholds.
- **Done when:** swapping two `detect:` lists and restarting moves the detections between cameras, with the tests above passing.

---

## E. Found in the pre-`main` evaluation (30 Nov 2026, after the dashboard merge)

Full run: prototype 84 ✅, engine 228 ✅, dashboard backend 11 ✅ (31 need the e2e stack), FL 6 ✅, frontend vitest 36 ✅ + `tsc` + `next build` ✅, Playwright 24/31. Live chain prototype → engine → dashboard works (violence + unauth alerts, snapshots/clips served, WebSocket push in 0.45 s, confirm/dismiss with the key).
**Fixed before merging:** the e2e harness now runs the engine without a key (`e2e_tests/_env.py`), and an engine 401/403 no longer logs the operator out (`dashboard-backend/app/routers/alerts.py` → 502 "check ENGINE_API_KEY").

### E1. Settings "Save & apply" half-applies and fails — 🔴 High (demo-visible)
- **What:** Duplicate `tier_config` rows (see A1) make the tiers PUT fail with 422, after thresholds and similarity were already saved and the engine reloaded. The UI shows no success, but the threshold change is live.
- **Where:** `ZAIgaurd-alert-engine/db/init/schemas.sql` / `seed.sql` (no unique key), `dashboard-frontend/src/app/(app)/settings/page.tsx` (3 sequential PUTs).
- **Done when:** A1 is fixed (unique `(pipeline, min_confidence)`, seed `ON CONFLICT DO NOTHING`, duplicates removed), and the page saves in one request (or reports partial failure).

### E2. "Saved · engine reloaded" shown even when the reload failed — 🟠 Low
- **Where:** `settings/page.tsx` (`Saved`), `dashboard-backend/app/routers/config.py` `_reload` returns 200 with `engine_reloaded: false`.
- **Done when:** the UI shows a warning when `engine_reloaded` is false.

### E3. Test runs touch real data — 🟡 Medium
- **What:** (a) `FL-Project/tests/test_multi_client_simulation.py` starts a real FL server that overwrites `Zaiguard-Prototype/models/fl/canine_threat_head.pt` (happened on 30 Nov — previous model lost). (b) The engine test suite deletes the dev Qdrant `dismissed_alerts` collection and leaves `event_log`/`outbox` rows (`CAM_TEST_*`). (c) Prototype `StorageCleanup` deletes old `outputs/` dated folders at startup (see guide §0.6).
- **Done when:** the FL test exports to `tmp_path`; engine tests use the e2e ports or a separate DB/collection; test configs set `retention_days: 0`.

### E4. Prototype saturates the CPU — 🟡 Medium (see N1/N4)
- **Measured:** 1 camera (438×484, 30 fps) → 13.2 of 16 cores, 632 MB, 103 threads; live fps 2.8–10 vs cap 25; video plays at 0.44× real time; violence worker dropped 301 frames in 12 min.
- **Done when:** N1 (GPU) and N4 (session thread limits: `intra_op_num_threads` 2–4, `inter_op_num_threads` 1) are done and re-measured.

### E5. Evidence clips shorter than configured — 🟠 Low/Medium
- **Measured:** 21 clips of 8–18 frames (1.6–3.6 s) vs configured 3 s pre + 2 s post. Likely cause (unverified): pipeline lags capture time, so the buffer covers less wall-time. Recheck after E4.
- **Where:** `Zaiguard-Prototype/postproc/evidence.py` (`_save_clip`).

### E6. File cameras show "failed" at every loop — 🟠 Low
- **What:** At end of file the reader logs "Read failed — reconnecting", sets `failed`, waits 5 s. The dashboard briefly shows the camera as failed.
- **Where:** `Zaiguard-Prototype/ingestion/rtsp_reader.py` (~L111). **Fix:** rewind file sources (`CAP_PROP_POS_FRAMES = 0`) without changing status.

### E7. Violence thresholds and labels disagree across components — 🟠 Low
- **What:** prototype sends violence from p ≥ 0.50, engine threshold is 0.72 → 7 of 14 events dropped at Layer 1. Prototype `severity=medium` shows next to engine tier `HIGH`. Violence alerts report `scene.person_count=0` while firing.
- **Fix:** align `violence_min_confidence` with the engine threshold (or lower the engine's) once tuned on our footage; compute severity in one place.

### E8. `zone_label` differs by classifier for the same camera — 🟠 Low
- **What:** unauth uses the schedule label (`unauth_access.py:302`), violence the camera label (`violence.py`), dog_attack the raw camera id (`dog_threat.py:317`).
- **Fix:** one helper: camera label from `cameras.yaml`, falling back to the id.

### E9. Dismissals create duplicate rules; rule hour may surprise — 🟠 Low
- **What:** each dismiss of the same alert adds an identical 24 h rule; the rule covers the alert's local hour only (e.g. 12–12), so dismissing at 13:01 doesn't cover "now". By design, but worth a UI hint.
- **Fix:** skip creating a rule identical to an active one; show the covered hour in the dismiss dialog.

### E10. Smaller inconsistencies — ⚪
- Prototype `ts_iso` has no timezone offset (engine stores UTC); violence `timestamp` is the window start (~5 s before `wall_time`).
- `docker-compose.yml` now uses `zaiguard_final_*` containers and Qdrant 6335, while older local setups run `zaiguard_*` on 6333 — `compose up` next to the old stack clashes on 5433/6381. Pick one and update `.env` files.
- `next build` warns about a second lockfile above the repo.
- `dashboard-backend/README.md` doesn't mention `ENGINE_API_KEY` (it's in `.env.example`).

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

### B1. Crash model can't detect crashes, only type them — 🔴 High
- **Update (2026-11-30):** label map confirmed: `0 sideswipe, 1 rear_end, 2 single, 3 head_on, 4 t_bone`. There is **no "no crash" class**, so "crash prob = 1 − p[0]" is meaningless (it is really "not sideswipe"). The table below was scored that way and is invalid as a detection test. `road_accident` is now `enabled: false`.
- **Fix needed:** a separate crash trigger decides *whether* a crash happened. Option: vehicle tracks from the backbone — boxes overlapping + sudden speed drop (same geometry/speed work as C1/dog-attack). Option: a binary crash/no-crash model. Then run this model only on triggered clips to label the type. Remove `accident_negative_class`; alert confidence comes from the trigger, the type from this model.
- **Old results** (Mixkit clips, 5 fps, 32-frame windows, wrong score):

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

### C3. Violence classifier — ✅ Integrated (2026-11-30), tuning left
- **Done:** `classifiers/violence.py` + `violence_features.py` (verbatim port of aasthac26/violence-detection). yolo11s-pose → 10 features → 32-frame GRU → run of 4 positives in 8 windows. Own worker thread, so pose (~100 ms CPU at 640 px) never blocks the other classifiers. Mean/std files in `models/`.
- **Test on upstream sample videos (30 Nov, CPU, every frame, pose 640):**

  | Video | Upstream repo | Ours | Note |
  |---|---|---|---|
  | violence.mp4 | alert 1.13 s, mean p 0.59 | alert 1.13 s, mean p 0.28 | corr 0.52 — backbone tracks a person in only 53/288 frames (N2) |
  | violence2.mp4 | alert 1.50 s, mean p 0.43 | alert 1.13 s, mean p 0.44 | corr 0.78, people count matches 95% of frames |
  | nonviolence.mp4 | **false alert** 1.13 s | no alert | ours is blind here (0 people found, N2), not smarter |

  Frame rate: at 15 fps / 5 fps violence2's mean p rises to 0.55 / 0.88 (velocity features grow when frames are skipped). Pose size: 480 ≈ 640 in results at half the cost; 384 starts to drift. Pose alone: 65 / 36 / 25 ms at 640 / 480 / 384.
- **Left:** (0) N2, N4, N5 above. (1) on CPU the worker drops frames when it falls behind, which inflates per-frame velocities — use GPU, a smaller `violence_pose_size`, or 1 camera. (2) Our person IDs come from the YOLOv8n tracks (IoU match), not the pose model's own tracker — results can differ slightly from the repo. (3) Validate on our own camera footage; licence of the upstream repo is unstated (YOLO11 is AGPL-3.0).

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
