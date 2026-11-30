"""
Dashboard backend test fixtures.

Unit tests (test_unit.py) need nothing running.
Integration tests (test_api.py) need Postgres with the alert engine's schema
and a running alert engine on the same database — run_all_tests.py provides
both (isolated e2e stack). Point them elsewhere with:
    POSTGRES_HOST / POSTGRES_PORT   (default 127.0.0.1:55433, the e2e stack)
    ENGINE_URL                      (default http://127.0.0.1:18000)

A throw-away prototype folder (config + outputs) is generated per session so
camera / evidence tests are deterministic and never touch the real prototype.
"""

from __future__ import annotations

import json
import os
import socket
import sys
import time
import uuid
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

os.environ.setdefault("POSTGRES_HOST", "127.0.0.1")
os.environ.setdefault("POSTGRES_PORT", "55433")
os.environ.setdefault("ENGINE_URL", "http://127.0.0.1:18000")
os.environ.setdefault("JWT_SECRET", "test-secret-" + uuid.uuid4().hex)
os.environ["ADMIN_USERNAME"] = "admin"
os.environ["ADMIN_PASSWORD"] = "zaiguard-admin"

# 1x1 JPEG
TINY_JPEG = bytes.fromhex(
    "ffd8ffe000104a46494600010100000100010000ffdb004300080606070605080707070909080a0c140d0c0b0b0c1912130f141d1a1f1e1d1a1c1c20242e2720222c231c1c2837292c30313434341f27393d38323c2e333432ffc0000b080001000101011100ffc4001f0000010501010101010100000000000000000102030405060708090a0bffc400b5100002010303020403050504040000017d01020300041105122131410613516107227114328191a1082342b1c11552d1f02433627282090a161718191a25262728292a3435363738393a434445464748494a535455565758595a636465666768696a737475767778797a838485868788898a92939495969798999aa2a3a4a5a6a7a8a9aab2b3b4b5b6b7b8b9bac2c3c4c5c6c7c8c9cad2d3d4d5d6d7d8d9dae1e2e3e4e5e6e7e8e9eaf1f2f3f4f5f6f7f8f9faffda0008010100003f00fbd3ffd9")


def _build_fake_prototype(base: Path) -> dict:
    (base / "config").mkdir(parents=True)
    (base / "config" / "cameras.yaml").write_text(
        "cameras:\n"
        "  - {camera_id: test_cam, label: Test entrance, source: 'device:0', enabled: true}\n"
        "  - {camera_id: test_cam2, label: Second camera, source: 'rtsp://x', enabled: true}\n", encoding="utf-8")
    (base / "config" / "schedules.yaml").write_text(
        "schedules:\n  - {camera_id: test_cam, restricted: true, allowed: []}\n", encoding="utf-8")
    (base / "config" / "thresholds.yaml").write_text(
        "extensions:\n  classifiers:\n    violence: {enabled: true}\n", encoding="utf-8")
    out = base / "outputs"
    (out / "status" / "frames").mkdir(parents=True)
    (out / "status" / "frames" / "test_cam.jpg").write_bytes(TINY_JPEG)
    (out / "status" / "cameras.json").write_text(json.dumps({
        "generated_at": time.time() + 3600,          # stays "fresh" for the whole session
        "cameras": [{"camera_id": "test_cam", "status": "connected", "fps": 12.5,
                     "person_count": 2, "dog_count": 1, "track_count": 3, "restricted_now": True}],
    }), encoding="utf-8")
    pid, day = str(uuid.uuid4()), "2026-10-15"
    ev = out / "clips" / day / pid
    ev.mkdir(parents=True)
    (ev / "snapshot.jpg").write_bytes(TINY_JPEG)
    (ev / "clip.webm").write_bytes(b"\x1aE\xdf\xa3 fake webm")
    (out / "alerts" / day).mkdir(parents=True)
    (out / "alerts" / day / f"{pid}.json").write_text(json.dumps(
        {"alert_id": pid, "event_type": "dog_attack", "meta": {"severity": "critical"},
         "extra": {"risk_score": 91, "fl_threat_prob": 0.87}}), encoding="utf-8")
    return {"frame_ref": f"clips/{day}/{pid}/snapshot.jpg", "prototype_alert_id": pid}


@pytest.fixture(scope="session")
def fake_prototype(tmp_path_factory) -> dict:
    base = tmp_path_factory.mktemp("prototype")
    info = _build_fake_prototype(base)
    os.environ["PROTOTYPE_DIR"] = str(base)
    return {"dir": base, **info}


def _reachable(host: str, port: int) -> bool:
    try:
        with socket.create_connection((host, port), timeout=2):
            return True
    except OSError:
        return False


@pytest.fixture(scope="session")
def client(fake_prototype):
    if not _reachable(os.environ["POSTGRES_HOST"], int(os.environ["POSTGRES_PORT"])):
        pytest.skip("Postgres not reachable — run via run_all_tests.py")
    from app.settings import get_settings
    get_settings.cache_clear()
    from fastapi.testclient import TestClient
    from app.main import create_app
    with TestClient(create_app()) as c:
        r = c.post("/api/auth/login", json={"username": "admin", "password": "zaiguard-admin"})
        assert r.status_code == 200, r.text
        yield c
