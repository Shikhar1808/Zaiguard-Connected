"""
e2e_tests/test_prototype_live.py — Stage 6b: the real prototype on real video.

Runs `Zaiguard-Prototype/main.py --no-preview` (the same entry point as
run_system.py --prototype) on the generated test video with a real YOLO26s
ONNX model, and checks the whole chain:

  video file -> reader -> sampler -> YOLO26s + ByteTrack -> classifiers
  -> deduplicator -> Alerter (JSONL/JSON) + FL feature buffer
  -> AlertEngineClient -> live alert engine -> alert_log

Uses a temporary config directory and working directory, so nothing is written
into the project's own config/ or outputs/. Runs in the prototype venv.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import uuid

import pytest
import requests
import yaml

from _env import E2E_DIR, ENGINE_URL, PROTO_DIR

ASSETS = E2E_DIR / "assets"
CAM = f"e2e_live_{uuid.uuid4().hex[:6]}"
RUN_SECONDS = 150


@pytest.fixture(scope="module")
def live_run(tmp_path_factory):
    video, model = ASSETS / "scene_person_dog.mp4", ASSETS / "yolo26s.onnx"
    if not video.exists() or not model.exists():
        pytest.skip("assets missing — run e2e_tests/prepare_assets.py")

    work = tmp_path_factory.mktemp("proto_live")
    cfg_dir = work / "config"
    cfg_dir.mkdir()

    thresholds = yaml.safe_load((PROTO_DIR / "config" / "thresholds.yaml").read_text(encoding="utf-8"))
    thresholds["thresholds"]["backbone_model"] = str(model)
    thresholds["app"]["alert_output_dir"] = str(work / "outputs")
    thresholds["app"]["retention_days"] = 0   # never auto-delete during a test run
    thresholds["extensions"]["alert_engine"]["url"] = ENGINE_URL
    thresholds["extensions"]["federated"]["enabled"] = True   # FL recording is off by default
    (cfg_dir / "thresholds.yaml").write_text(yaml.safe_dump(thresholds), encoding="utf-8")
    (cfg_dir / "cameras.yaml").write_text(yaml.safe_dump({"cameras": [{
        "camera_id": CAM, "label": "E2E live video", "source": str(video),
        "enabled": True, "fps_cap": 25, "width": 1280, "height": 720,
        "allow_fallback": False,     # never fall back to a real webcam in tests
    }]}), encoding="utf-8")
    (cfg_dir / "schedules.yaml").write_text(yaml.safe_dump({"schedules": [{
        "camera_id": CAM, "label": "E2E always restricted", "restricted": True, "allowed": [],
    }]}), encoding="utf-8")

    log_path = work / "prototype.log"
    proc = subprocess.Popen(
        [sys.executable, str(PROTO_DIR / "main.py"), "--config", str(cfg_dir),
         "--no-preview", "--log", "INFO"],
        cwd=work, stdout=open(log_path, "w", encoding="utf-8"), stderr=subprocess.STDOUT,
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
    )
    jsonl = work / "outputs" / "alerts" / "alert_log.jsonl"
    deadline = time.time() + RUN_SECONDS
    while time.time() < deadline and proc.poll() is None:
        if jsonl.exists():
            types = {json.loads(l)["event_type"] for l in jsonl.read_text().splitlines() if l}
            if {"unauth_access", "dog_attack"} <= types:
                time.sleep(4)          # let the async engine sends finish
                break
        time.sleep(1)
    exited_early = proc.poll() is not None
    proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()

    alerts = [json.loads(l) for l in jsonl.read_text().splitlines()] if jsonl.exists() else []
    return {"work": work, "log": log_path.read_text(encoding="utf-8", errors="replace"),
            "alerts": alerts, "exited_early": exited_early}


def _engine_alerts_for(cam: str) -> list[dict]:
    r = requests.get(f"{ENGINE_URL}/alerts", params={"limit": 500, "format": "json"}, timeout=10)
    return [a for a in r.json()["alerts"] if a["camera_id"] == cam]


def test_pipeline_starts_with_real_model(live_run):
    log = live_run["log"]
    assert not live_run["exited_early"], log[-3000:]
    assert "Config loaded | cameras=1" in log
    assert "mode=ONNX" in log and "PASSTHROUGH" not in log, log[-3000:]
    assert "Pipeline running" in log


def test_unauth_access_alert_from_video(live_run):
    hits = [a for a in live_run["alerts"] if a["event_type"] == "unauth_access"]
    assert hits, "no unauth_access alert produced from the video:\n" + live_run["log"][-3000:]
    assert hits[0]["camera_id"] == CAM and hits[0]["confidence"] >= 0.5


def test_dog_attack_alert_from_video(live_run):
    hits = [a for a in live_run["alerts"] if a["event_type"] == "dog_attack"]
    assert hits, "no dog_attack alert produced from the video:\n" + live_run["log"][-3000:]


def test_full_alert_json_written(live_run):
    files = list((live_run["work"] / "outputs" / "alerts").glob("*/*.json"))
    ids = {f.stem for f in files}
    assert {a["alert_id"] for a in live_run["alerts"]} <= ids


def test_fl_feature_buffer_written(live_run):
    buf = live_run["work"] / "outputs" / "fl_features.jsonl"
    assert buf.exists(), "dog classifier did not record FL training features"
    rows = [json.loads(l) for l in buf.read_text().splitlines() if l]
    assert rows and all(len(r["features"]) == 8 and r["label"] in (0, 1) for r in rows)


def test_engine_received_prototype_alerts(live_run):
    log = live_run["log"]
    assert "returned HTTP" not in log and "unreachable" not in log, log[-2000:]
    stored = _engine_alerts_for(CAM)
    assert any(a["pipeline"] == "unauth_access" for a in stored), \
        "unauth_access alert never reached the alert engine"
    dog_conf = max((a["confidence"] for a in live_run["alerts"]
                    if a["event_type"] == "dog_attack"), default=0)
    cfg = requests.get(f"{ENGINE_URL}/config", timeout=10).json()
    if dog_conf >= cfg["thresholds"]["dog_attack"]["base_threshold"] * 1.10:
        assert any(a["pipeline"] == "dog_attack" for a in stored), \
            "dog_attack alert above the engine threshold never reached alert_log"
