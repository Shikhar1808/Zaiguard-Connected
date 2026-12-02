# Running several cameras

## Rules

- At least one enabled camera is required; there is no fixed maximum.
- Each camera has its own reader thread. If its source can't be opened, it shows
  NO INPUT and retries every 5 s. It is never replaced by another camera's feed.
- **All cameras share one YOLO thread and one violence thread.** These set how
  many cameras a PC can handle. When they fall behind, frames are dropped and
  alerts are delayed.

## How many cameras can one PC handle?

Add up the frames per second sent to the AI models (`sample_fps`) for all
cameras, and stay below what the PC can process.

Measured on 1 Dec 2026 on an i5-13450HX with an RTX 3050 6 GB. Each
setup ran for 90 s on ~3-minute video files with repeated content, with the preview off and the alert
engine off. The 4 × 25 fps setup ran twice and the others once. Real cameras
have not been tested.

"Frames lost" covers the queue between the sampler and YOLO.

| Setup | YOLO fps per camera | Frames lost before YOLO | Violence |
|---|---|---|---|
| 1 camera at 25 fps, all default detections | 24.5 | 0 % | keeps up |
| 2 cameras at 25 fps, all default detections | 24 | 0.8 % | **falls behind** (18–20 fps each) |
| 4 cameras at 25 fps, all default detections | **13–16** | **42–44 %** | **falls behind** (9–12 fps each) |
| 4 cameras: 1 violence at 25 fps + 3 `unauth_access` at 5 fps | 24.5 + 3 × 5.0 | 0 % | keeps up |
| 8 cameras: `unauth_access` only, at 5 fps | 8 × 5.0 | 0 % | not used on any camera |

With four cameras on all default detections, YOLO reached about 55–57 fps in
total. Violence processed about 38–43 fps in total in the 2- and 4-camera runs,
so run it on **one camera at 25 fps**. The faster YOLO code didn't speed violence up:
it now gets more frames than it can handle, and drops more of them. These are measured limits, not
guarantees: leave some spare capacity, and test your own setup.

In the log, the sampler's `dropped, backbone behind` warning and
`ViolenceClassifier behind` mean this PC is overloaded. A single
`ViolenceClassifier behind` right after startup is normal.

## Settings (`config/cameras.yaml`)

```yaml
cameras:
  - camera_id: pc1_lobby
    source: rtsp://...
    detect: [violence]          # needs the full frame rate

  - camera_id: pc1_gate
    source: rtsp://...          # a low-resolution sub-stream URL also works here
    detect: [unauth_access]
    sample_fps: 5               # missing = motion_sample_fps in thresholds.yaml
```

- The rate used is the lower of `sample_fps` (or the global rate) and `fps_cap`. The
  sampler, the tracker and the low-rate warning all use it. A source that delivers
  fewer frames than this isn't detected.

- **Only lower `sample_fps` on cameras that just run `unauth_access`.** The other
  detections count frames or measure movement per frame, so fewer frames changes
  their results (violence was trained at about 30 fps). Startup logs a warning when
  a camera's rate is below `motion_sample_fps`; lowering the global rate doesn't warn.
  `unauth_access` counts frames too, so its alerts take longer: with
  `unauth_min_frames: 7`, the window covers 1.4 s at 5 fps instead of 0.28 s. Its accuracy at 5 fps
  hasn't been measured.
- `detect:` doesn't reduce YOLO's work, because every sampled frame still goes
  through YOLO. It does reduce the work after YOLO, especially for violence.
- **Sub-streams:** use the camera's sub-stream URL as `source`. Snapshots and
  clips are made from the same stream, so their quality drops too.

## Using several PCs

Run one prototype on each PC for its own cameras. All of them send alerts to one
alert engine.

1. **Give every camera a unique `camera_id` across all PCs**, such as `pc1_gate`
   and `pc2_gate`. The engine removes repeats by camera, zone and alert type. In
   a test with two senders, unique IDs stored both alerts; with the same ID on
   both, **the engine dropped one of the two alerts as a repeat**.
2. In each prototype's `.env`, set `ALERT_ENGINE_URL` to the engine PC (for
   example `http://192.168.1.10:8000`) and `ALERT_ENGINE_API_KEY` to the
   engine's `API_KEY`. Always set a key when the engine is reachable on a network.
3. Start the engine with `--host 0.0.0.0`, and allow port 8000 through its
   firewall only for the prototype PCs. This is plain HTTP, so the key can be
   read on the network: use a trusted network, a VPN or HTTPS.
4. Keep every PC's clock synced. Alerts use the sending PC's clock.

**Limits:** the dashboard reads camera status, snapshots and clips from one
prototype folder, so alerts from other PCs appear without them. Cameras aren't
assigned automatically, and nothing takes over if a PC fails. The test used two
processes on one PC, not a real network.

## Speed options that were tested but not used

| Option | Result |
|---|---|
| Batching frames | 6–16 % faster per frame across two tests; up to 3 of 400 frames had different detections |
| FP16 | No consistent gain (up to 13 % faster back to back, but 40–47 % slower after 40 ms gaps in a repeat test); 11 of 500 frames had extra or missing detections |
| TensorRT 10 | Model alone: median 20 % faster (40 % with FP16), but adds 2.2 GB and takes 107 s (298 s) on first load. Extra or missing detections on 4 (18) of 500 frames. Best next step if more speed is needed, after checking its accuracy on real footage. |
| GPU video decoding (OpenCV D3D11) | Slower on 720p H.264: about 8 ms per read vs 2 ms, with slightly more CPU. CPU decoding uses about 0.11–0.15 cores per 720p camera at 25 fps. 1080p, 4K and H.265 weren't tested. |
