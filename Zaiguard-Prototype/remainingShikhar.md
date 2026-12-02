# Remaining Work — ZaiGuard (Prototype + Alert Engine)

Single tracker for everything left to fix or build across both components.
Updated **30 Nov 2026** (evening): most High and Medium items are fixed (first
table). **Open High: E12 (dog false alarms), B1
tuning (crash trigger unproven, still off) and B6 (needs a real camera).** Also
open: the Low items (A7, B4, B5, B7, B8, C6–C10, E2, E5–E11, E16–E18), **E13** (camera limits; Medium) and C3 tuning.

Each item has **What**, **Where**, and **Done when**, so it can be picked up
directly. IDs (A1, B2, …) are stable — refer to them in commits and PRs.
Implementation sketches for larger features are in
`FUTURE_IMPLEMENTATION_GUIDE.md` (see the note in C1 about its snippet).

---

## ✅ Fixed on 30 Nov 2026 (branch `fixes-high-medium`)

Tests after: prototype 102, engine 233, FL 7 (+6 stage 5), dashboard backend 43 with the full stack, Playwright 31, frontend 36 + `tsc`.
The numbers below are from before the sampler fix; newer 1/2/4-camera results are in E13.
Live check (1 camera, `violence.mp4`, GPU): **0.74 CPU cores** (was 13.2), 70–89 threads (was 103),
GPU 17 % avg / 577 MB, backbone 16 ms/frame, ~16 fps (was 2.8–10), no violence frame drops (was 301 in 12 min).

| ID | Fix | Where |
|---|---|---|
| N1 / E4 | GPU: only `onnxruntime-gpu[cuda,cudnn]` (CPU wheel removed, platform markers for mac / Py 3.10), `ort.preload_dlls()`, CPU fallback logged as WARNING. GPU: yolov8n 7 ms, pose 13 ms, crash model 31 ms. | `pyproject.toml`, `uv.lock`, `inference/backbone.py` |
| N4 | All sessions: `allow_spinning=0`, `onnx_intra_threads` (4), 1 inter-op thread. | `backbone._session_options` |
| N2 | BGR → RGB before YOLO. Person found: nonviolence 0 → 93 %, violence 33 → 59 %, violence2 100 → 83 %. | `backbone._preprocess` |
| N5 | Violence fires only on a frame with a matched person; `involved_ids` never empty in the eval. | `classifiers/violence.py` |
| N3 | `detect: [...]` per camera; missing = all, `[]` = none, typo = startup error; unauth without schedule = always restricted. Old `cameras:` lists removed. | `core/config_loader.py`, `inference/classifier_runner.py`, `config/cameras.yaml` |
| A1 / E1 | Startup removes duplicate `tier_config` rows and overlapping time windows (both seed files had run; rows 1–5 came from the deleted `02_seed_data.sql`), adds a unique `(pipeline, min_confidence)` index; seed uses `ON CONFLICT`; multipliers load in fixed order (newest wins). Settings page names the step that failed and what is already saved. | `db/runtime_schema.py`, `db/init/*.sql`, `config/thresholds.py`, `settings/page.tsx` |
| A2 | Dedup compares capture times: two events more than a TTL apart are separate incidents, so a spooled replay can't swallow the live alert. | `layers/dedup.py` (+3 tests) |
| A3 | `.env` also read from the project root; warning at startup when the engine API key is empty. | `core/config_loader.py`, `postproc/alert_engine_client.py` |
| A5 | Crash model runs in its own worker thread, only after a trigger. | `classifiers/road_accident.py` |
| A6 | Engine ignores a `CURL_CA_BUNDLE` that points to a missing file (set machine-wide by the PostgreSQL installer here); tests no longer need `env -u`. | `ZAIgaurd-alert-engine/config/settings.py` |
| B1 | Crash **trigger** from vehicle tracks (new contact + hard braking, ≥ 1.5 box sizes/s, edge boxes ignored), then the model names the type. No false alarm on 4 normal clips; still **off** until tuned (B6). | `classifiers/road_accident.py`, guide §5.4 |
| B2 | Already done by the dashboard merge: `EvidenceRecorder` saves clips headless. | `postproc/evidence.py` |
| B3 | Schedule windows take `days: [mon, …]`; overnight windows belong to their start day. | `core/config_loader.py`, `config/schedules.yaml` |
| C1 | Dog classifier exists (`dog_threat.py`, teammate). | — |
| C2 | `mean_speed_px_per_s` and `frame_motion_score` filled. | `backbone.py`, `frame_sampler.py` |
| C4 / C5 | Dashboard + live feed (pg_notify) from the dashboard merge. | `dashboard-*` |
| E3 / A4 | FL test exports to `tmp_path`. Engine tests always use the throwaway e2e stack (ports 55433 / 56381 / 56333) and abort if settings point elsewhere; 232 pass there and the dev data snapshot was identical before and after. Prototype e2e runs use a temp output dir and `retention_days: 0`. A first attempt deleted all `CAM_*` rows from the dev DB, which `simulate_traffic.py` also uses — removed; don't clean shared data by ID prefix. Manual prototype runs with the normal config still clean up old outputs (guide §0.7). | `FL-Project/`, `ZAIgaurd-alert-engine/tests/conftest.py`, `e2e_tests/` |
| new | Frame sampler gave ~15 fps from a 30 fps feed capped at 25 (gap rule) → now schedules slots, ~25 fps. | `ingestion/frame_sampler.py` |
| new | A violence alert below `violence_min_confidence` no longer starts the 30 s cooldown. | `classifiers/violence.py` |

**Still open from High:** **E12** (dog false alarms), **B1** (crash trigger unproven) and **B6** — real camera + tuning (needs hardware; includes the crash
trigger on ground-level crash footage — the local crash clips are drone shots where yolov8n
finds almost no vehicles).

---

## E. Found in the pre-`main` evaluation (30 Nov 2026, after the dashboard merge)

Full run: prototype 84 ✅, engine 228 ✅, dashboard backend 11 ✅ (31 need the e2e stack), FL 6 ✅, frontend vitest 36 ✅ + `tsc` + `next build` ✅, Playwright 24/31. Live chain prototype → engine → dashboard works (violence + unauth alerts, snapshots/clips served, WebSocket push in 0.45 s, confirm/dismiss with the key).
**Fixed before merging:** the e2e harness now runs the engine without a key (`e2e_tests/_env.py`), and an engine 401/403 no longer logs the operator out (`dashboard-backend/app/routers/alerts.py` → 502 "check ENGINE_API_KEY").

### E1. Settings "Save & apply" half-applies and fails — 🔴 High (demo-visible)  ✅ **Fixed 30 Nov** — see the table at the top
- **What:** Duplicate `tier_config` rows (see A1) make the tiers PUT fail with 422, after thresholds and similarity were already saved and the engine reloaded. The UI shows no success, but the threshold change is live.
- **Where:** `ZAIgaurd-alert-engine/db/init/schemas.sql` / `seed.sql` (no unique key), `dashboard-frontend/src/app/(app)/settings/page.tsx` (3 sequential PUTs).
- **Done when:** A1 is fixed (unique `(pipeline, min_confidence)`, seed `ON CONFLICT DO NOTHING`, duplicates removed), and the page saves in one request (or reports partial failure).

### E2. "Saved · engine reloaded" shown even when the reload failed — 🟠 Low
- **Where:** `settings/page.tsx` (`Saved`), `dashboard-backend/app/routers/config.py` `_reload` returns 200 with `engine_reloaded: false`.
- **Done when:** the UI shows a warning when `engine_reloaded` is false.

### E3. Test runs touch real data — 🟡 Medium — ✅ fixed and verified
- **Verified:** FL stage 5 passes 6/6; the real models, the `FL-Project/` file listing and the dev data snapshot were unchanged. The laptop package was also missing `src/__init__.py` (fixed). Manual prototype runs with the normal config still delete old outputs (guide §0.7).
- **Was reopened:** `e2e_tests/test_fl_federation.py` (stage 5 of `run_all_tests.py`) still overwrote the real `canine_threat_head.pt` and replaced the laptop zip in `FL-Project/`. It now exports to a temp path, checks the real model's hash, and builds the package from a temp copy.
- **What:** (a) `FL-Project/tests/test_multi_client_simulation.py` starts a real FL server that overwrites `Zaiguard-Prototype/models/fl/canine_threat_head.pt` (happened on 30 Nov — previous model lost). (b) The engine test suite deletes the dev Qdrant `dismissed_alerts` collection and leaves `event_log`/`outbox` rows (`CAM_TEST_*`). (c) Prototype `StorageCleanup` deletes old `outputs/` dated folders at startup (see guide §0.6).
- **Done when:** the FL test exports to `tmp_path`; engine tests use the e2e ports or a separate DB/collection; test configs set `retention_days: 0`.

### E4. Prototype saturates the CPU — 🟡 Medium (see N1/N4)  ✅ **Fixed 30 Nov** — see the table at the top
- **Measured:** 1 camera (438×484, 30 fps) → 13.2 of 16 cores, 632 MB, 103 threads; live fps 2.8–10 vs cap 25; video plays at 0.44× real time; violence worker dropped 301 frames in 12 min.
- **Done when:** N1 (GPU) and N4 (session thread limits: `intra_op_num_threads` 2–4, `inter_op_num_threads` 1) are done and re-measured.

### E5. Evidence clips shorter than configured — 🟠 Low
- **Measured:** 21 clips of 8–18 frames (1.6–3.6 s) vs configured 3 s pre + 2 s post. **After GPU (30 Nov):** 2.6–4.6 s; the short ones line up with the 5 s reconnect gap of a looping file (E6), the rest keep ~4.3 of 5 frames/s at ~16 fps input. Recheck after E6.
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

### E12. `dog_attack` false alarms on people fighting — 🔴 High (demo-visible) — **open**
- **Measured:** 16 alerts (2 cameras) and 14 (4 cameras) from the `violence2` video, confidence 0.58–0.81. 4 of 30 snapshots checked: no dog in any, 3 had a "dog" box on people. YOLOv8n mislabelling is likely, not confirmed.
- **Until fixed:** leave `dog_attack` out of `detect:` on cameras watching people.

### E13. Many cameras at full frame rate can't keep up — 🟡 Medium — **improved 1 Dec, limits remain**
- **Cause (timed):** one thread ran YOLO (~16 ms with 4 cameras), image preparation (~5 ms), post-processing (~2.6 ms) and tracking (~1 ms).
- **Fixed:** post-processing 2.4 → 0.5 ms (identical detections on 3,209 frames; tracking identical in 4 threaded tests) and image preparation in its own thread (`inference/backbone.py`). 4-camera **YOLO** total in an old/new/old/new comparison: 42.4 and 42.4 → **54.5 and 57.2 fps (~32 % faster)**. **Violence didn't speed up** (~41 → 40–43 fps in total); its drops rose from ~95 to ~1,280 per 90 s, so it's the next limit.
- **Also:** `core/power.py` turns off Windows power throttling for the app (YOLO steps alone: 65–67 ms by default → 15–17 ms; throttling is the likely cause, not proven). `sample_fps` sets the AI frame rate per camera, and the tracker uses the same rate (never above `fps_cap`, so `phone_01` now runs at 15, not 25).
- **Fixed after review:** 5 fps cameras' clips lost 20–33 % of their frames and played too fast (now 4.8–5.2 s for a 5 s event, 4.4 s right after startup; was 3.2–4.2 s). A model error or bad frame now skips that frame instead of stopping detection on every camera (first and every 100th error logged).
- **Keeps up:** 1 camera at 25 fps; 1 violence at 25 fps + 3 unauth at 5 fps; 8 unauth-only at 5 fps. Video files, one 90 s run each.
- **Doesn't keep up:** 2 cameras at 25 fps with violence on both (YOLO is fine; violence gets 18–20 fps each), or 4 cameras at 25 fps (42–44 % of frames lost). Violence handles ~38–43 fps in total, so use it on one camera.
- **Not used:** batching, FP16, TensorRT, GPU decoding. Reasons, numbers and setup: `docs/MULTI_CAMERA.md`.
- **Left:** test real cameras, longer runs and sub-streams; speed up the violence worker (pose model) if two violence cameras are needed; `unauth_access` accuracy at 5 fps hasn't been measured.

### E18. Small backbone issues from the review — 🟠 Low — **open**
- The tracker isn't updated when a frame has no detections, so an old track ID can come back even after 60 s in an empty scene. Not new; could affect per-track cooldowns and history.
- `Pipeline.stop()` doesn't join the image-preparation thread (a daemon that stops within ~0.5 s; no leak seen).
- `tests/test_power.py` expects the Windows call to succeed, so it could fail on unsupported Windows versions (the app only logs a warning).

### E17. Several PCs: evidence only from one of them — 🟠 Low — **open**
- Several prototypes can send alerts to one engine if every `camera_id` is unique (tested with two senders on one PC; with the same ID, one of two alerts was dropped as a repeat). The dashboard reads status, snapshots and clips from one prototype folder, so other PCs' alerts appear without them. Needs shared storage or uploads.

### E14. Code mixes the host and database clocks — 🟡 Medium — ✅ fixed, small limits remain
- **Verified:** dashboard backend full-stack tests 10/10 clean (was 3/8), including runs where the DB clock was ahead during the tests that used to fail. The new expiry test fails on the old rule code and passes on the new.
- **Limits:** analytics allows 1 min of difference; if the DB clock steps back right after "expire now", the rule stays active until it catches up. Keep the clocks synced.
- **What:** dashboard backend tests were flaky (3 of 8 runs clean). New rows could look like the future and go uncounted, and an expired rule could keep suppressing for a moment. Likely cause (unproven): the clocks differ by up to ~1 s.
- **Fix:** rolling ranges ("last 24h") allow 1 min of skew (chosen end times stay exact); rule expiry uses the database clock.

### E15. Sampler log hid dropped frames — 🟠 Low — ✅ fixed
- **Limit:** with `motion_threshold` > 0 (repo: 0), the overload branch can count more frames than were due.
- Frames that didn't fit in the queue were counted as sent. They're now counted as dropped, and the periodic report is a WARNING when there are new drops. Which frames are kept didn't change. `rtsp_reader.py` still drops frames silently when `raw_frames` is full.

### E16. FL venv points at an older checkout — 🟠 Low (this machine only) — **open**
- `FL-Project/.venv/Lib/site-packages/_editable_impl_test.pth` adds `C:\Users\saxen\Desktop\work\capstone\FL-Project`, so a script can import the old `src`. Reinstall the venv or remove that line after checking nothing needs it.

### E11. `main.py` always logs into `Zaiguard-Prototype/logs/` — ⚪
- Gitignored, but there's no flag to send logs elsewhere (test runs write into the repo folder).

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

### A1. Duplicate config rows make thresholds unpredictable — 🔴 High  ✅ **Fixed 30 Nov** — see the table at the top
- **What:** The live DB has 10 overlapping `time_multiplier_config` rows (seed has 5; ids 6–10 are extra, e.g. hour 2 ×0.70 *and* ×0.85) and duplicated `tier_config` rows (ids 18–29 repeat 1–17). `config/thresholds.py` loads time multipliers with no `ORDER BY`, and `get_time_multiplier()` returns the first match, so the multiplier depends on Postgres row order.
- **Where:** `ZAIgaurd-alert-engine/config/thresholds.py` (`_reload`, `get_time_multiplier`); `db/init/02_seed_data.sql` (the `tier_config` inserts have no unique key or `ON CONFLICT`).
- **Done when:** loading is deterministic (`ORDER BY id`); the extra rows are removed after checking where they came from; `tier_config` has a unique `(pipeline, min_confidence)` constraint; a test shows overlapping windows resolve the same way every time.

### A2. Resent (spooled) alerts suppress fresh live alerts — 🔴 High  ✅ **Fixed 30 Nov** — see the table at the top
- **What:** After the engine comes back, the edge replays spooled alerts. The engine's Redis dedup works on *arrival* time, so an old replayed alert opens a new incident and the real live alert that follows is dropped as a duplicate (seen in testing: a live alert at 21:16:31 was dropped behind a replay from 21:15:23).
- **Where:** `Zaiguard-Prototype/postproc/alert_engine_client.py` (`_deliver`, `_flush_spool`); `ZAIgaurd-alert-engine/layers/dedup.py`.
- **Done when:** a replayed event older than the dedup TTL can't block newer live events (e.g. the engine skips Layer 3 for events whose `timestamp` is older than the TTL but still writes them to `alert_log`); a test covers the "engine down → spool → restart → live alert" sequence.

### A3. `--config` outside the repo loses the API key — 🟡 Medium  ✅ **Fixed 30 Nov** — see the table at the top
- **What:** `.env` is only searched in the config dir and its parent, so a config dir elsewhere gets an empty `ALERT_ENGINE_API_KEY`, and every send gets 401 and is spooled.
- **Where:** `Zaiguard-Prototype/core/config_loader.py` (`_load_env_file`).
- **Done when:** the project-root `.env` (next to `main.py`) is also loaded, and startup logs a warning when the engine is enabled but no API key is set.

### A4. Engine tests leave rows in the live DB — 🟠 Low  ✅ **Fixed 30 Nov** — tests no longer use the live DB (see E3 at the top)
- **What:** After the suite, processed `outbox` rows remain whose `alert_id`s aren't in `alert_log`.
- **Where:** `ZAIgaurd-alert-engine/tests/test_feedback.py` cleanup helpers (they delete by `payload->>'camera_id'`; some tests' rows don't match).
- **Done when:** a full test run leaves `outbox`, `alert_log` and `suppression_rules` as it found them.

### A5. Frames dropped under load with both classifiers — 🟡 Medium  ✅ **Fixed 30 Nov** — see the table at the top
- **What:** About 30 s into a run with `unauth_access` + `road_accident`, the log repeats `sampled_frames full — dropped`. Crash inference takes ~240 ms on CPU (up to 4 s under load) and blocks the single classifier thread.
- **Where:** `inference/classifier_runner.py`, `classifiers/road_accident.py`.
- **Done when:** crash inference runs off the classifier thread (its own worker, or a larger stride when queues are full), and a 4-camera run shows no sustained drops.

### A6. Machine environment: broken `CURL_CA_BUNDLE` — 🟡 Medium (setup, not code)  ✅ **Fixed 30 Nov** — see the table at the top
- **What:** This Windows machine has `CURL_CA_BUNDLE` pointing to a missing PostgreSQL cert file. It breaks HTTPS in Python `requests`, so the sentence model can't load and semantic suppression (Layer 4B) is silently off. Tests and live runs only work with `env -u CURL_CA_BUNDLE`.
- **Where:** Windows system environment variables.
- **Done when:** the variable is removed or fixed, and the README setup section mentions the symptom.

### A7. `GET /config` is readable without a key — ⚪ Decide
- **What:** All thresholds and suppression settings are visible to anyone on the network. Possibly intended for the dashboard.
- **Done when:** decided; if not intended, add `require_api_key` to `GET /config`.

---

## B. Gaps inside built features

### B1. Crash model can't detect crashes, only type them — 🔴 High  ✅ **Fixed 30 Nov** — see the table at the top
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

### B2. Clips only exist when the preview window runs — 🟡 Medium  ✅ **Fixed 30 Nov** — see the table at the top
- **What:** Headless mode (`--no-preview`) saves snapshots but no clips. `clip_path` never reaches the JSONL or the engine, because the clip is written after the alert is sent.
- **Where:** `postproc/preview.py` (clip buffer lives here), `postproc/deduplicator.py`, `postproc/alerter.py`.
- **Done when:** clip buffering and saving live in a thread that runs headless too, and `clip_path` (or a follow-up update) reaches the engine.

### B3. Schedules ignore day of week — 🟡 Medium  ✅ **Fixed 30 Nov** — see the table at the top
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

### C1. Dog attack classifier — 🟡 Medium  ✅ **Fixed 30 Nov** — see the table at the top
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

### C2. Speed and motion fields are always 0 — 🟡 Medium (needed by C1)  ✅ **Fixed 30 Nov** — see the table at the top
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

### C4. Web dashboard — 🟡 Medium  ✅ **Fixed 30 Nov** — see the table at the top
- **What:** No code (`Zaiguard-Prototype/dashboard/` is an empty package). Planned: FastAPI backend (`/api/alerts`, `/api/alerts/{id}`, `/api/cameras`, `/api/clips/{file}`, `WS /ws/alerts`) and a Next.js frontend (overview, alert list/detail, camera matrix, clip player, Dismiss/Confirm buttons calling the engine's `POST /feedback` with the API key).
- **Where:** `FUTURE_IMPLEMENTATION_GUIDE.md` §2–3; diagrams 5 and 7 in `ARCHITECTURE_DIAGRAMS.md`.
- **Done when:** an operator can see live alerts, play the clip, and dismiss/confirm from the browser.

### C5. Live alert feed (engine → dashboard) — 🟡 Medium (needed by C4)  ✅ **Fixed 30 Nov** — see the table at the top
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

1. **B6** — real camera for an hour, count false alarms, tune `unauth_*`, `violence_*`, then the crash trigger on ground-level footage before `road_accident.enabled: true`.
2. **E6, E7** — looping-file reconnect and violence threshold alignment (both visible in a demo).
3. **E2, E8, E9, A7** — small consistency fixes.
4. **B4, B5, B7, B8, C6, C7** — completeness.
5. **C8, C9, C10** — as decided.
