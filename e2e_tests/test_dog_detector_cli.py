"""
e2e_tests/test_dog_detector_cli.py — Stage 7: standalone dog-threat detector.

Runs `dog-threat-detector-main/detect_threat.py` as a user would (YOLO tracking
on a video, annotated output video, optional dispatch to the alert engine)
and checks the threat reaches the live alert engine.

Runs in the dog-threat-detector venv.
"""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import time

import cv2
import pytest
import requests

from _env import DOG_DIR, E2E_DIR, ENGINE_URL, REDIS_PORT

ASSETS = E2E_DIR / "assets"
DEDUP_KEY = "dog_detector_standalone:dog_detector_standalone:dog_attack"


def _redis_del(key: str) -> None:
    """Clear the engine's burst-dedup key so this run is not merged with earlier ones."""
    with socket.create_connection(("127.0.0.1", REDIS_PORT), timeout=3) as s:
        s.sendall(f"*2\r\n$3\r\nDEL\r\n${len(key)}\r\n{key}\r\n".encode())
        s.recv(64)


@pytest.fixture(scope="module")
def detector_run(tmp_path_factory):
    video, model = ASSETS / "scene_person_dog.mp4", ASSETS / "yolo26s.pt"
    if not video.exists() or not model.exists():
        pytest.skip("assets missing — run e2e_tests/prepare_assets.py")
    work = tmp_path_factory.mktemp("dog_cli")
    _redis_del(DEDUP_KEY)
    before = {a["alert_id"] for a in requests.get(
        f"{ENGINE_URL}/alerts", params={"limit": 500, "format": "json"}, timeout=10).json()["alerts"]}
    proc = subprocess.run(
        [sys.executable, str(DOG_DIR / "detect_threat.py"), str(video),
         "--model", str(model), "--output", str(work / "annotated.mp4"),
         "--alert-engine", f"{ENGINE_URL}/events"],
        cwd=work, capture_output=True, text=True, timeout=600,
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
    )
    time.sleep(1)
    after = requests.get(f"{ENGINE_URL}/alerts", params={"limit": 500, "format": "json"},
                         timeout=10).json()["alerts"]
    new = [a for a in after if a["alert_id"] not in before
           and a["camera_id"] == "dog_detector_standalone"]
    return {"proc": proc, "work": work, "new": new}


def test_detector_runs_to_completion(detector_run):
    p = detector_run["proc"]
    assert p.returncode == 0, (p.stdout + p.stderr)[-3000:]
    assert "Inference complete" in p.stdout


def test_annotated_video_written(detector_run):
    cap = cv2.VideoCapture(str(detector_run["work"] / "annotated.mp4"))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    assert n > 100, f"annotated output has {n} frames"


def test_threat_dispatched_to_engine(detector_run):
    assert detector_run["new"], (
        "detector finished but no dog_attack alert reached the alert engine "
        "(detector swallows send errors silently)\n" + detector_run["proc"].stdout[-1500:]
    )
    a = detector_run["new"][0]
    assert a["pipeline"] == "dog_attack" and a["tier"] in ("HIGH", "MEDIUM")
