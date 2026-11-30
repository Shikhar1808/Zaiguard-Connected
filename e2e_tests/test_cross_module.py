"""
e2e_tests/test_cross_module.py — Stage 4: whole-system end-to-end tests.

Drives the REAL upstream code against the LIVE alert engine:

  Zaiguard-Prototype:
    UnauthAccess / DogThreat classifier -> Deduplicator -> Alerter thread
      -> local JSONL + JSON files
      -> AlertEngineClient (HTTP) -> alert engine /events -> alert_log
  dog-threat-detector-main:
    send_alert_engine_event() -> alert engine /events -> alert_log

Runs in the prototype's virtualenv. Started by run_all_tests.py after the
engine is up.
"""

from __future__ import annotations

import json
import queue
import threading
import time
import uuid

import pytest
import requests

from _env import DOG_DIR, ENGINE_URL, PROTO_DIR, add_to_path

add_to_path(PROTO_DIR, DOG_DIR)

import producers  # noqa: E402
from core.config_loader import load_config  # noqa: E402
from core.logger import log  # noqa: E402
from postproc.alert_engine_client import AlertEngineClient  # noqa: E402
from postproc.alerter import Alerter  # noqa: E402

RUN = uuid.uuid4().hex[:6].upper()


def engine_alerts() -> list[dict]:
    r = requests.get(f"{ENGINE_URL}/alerts", params={"limit": 500, "format": "json"}, timeout=10)
    r.raise_for_status()
    return r.json()["alerts"]


def wait_for_engine_alert(predicate, timeout: float = 20.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        for a in engine_alerts():
            if predicate(a):
                return a
        time.sleep(0.5)
    pytest.fail("expected alert never appeared in the alert engine's alert_log")


@pytest.fixture(scope="module")
def engine_config() -> dict:
    r = requests.get(f"{ENGINE_URL}/config", timeout=10)
    r.raise_for_status()
    return r.json()


@pytest.fixture
def log_lines():
    lines: list[str] = []
    sink = log.add(lambda m: lines.append(str(m)), level="DEBUG")
    yield lines
    log.remove(sink)


# ── prototype configuration still targets the alert engine ───────────────────

def test_prototype_config_enables_alert_engine():
    cfg = load_config(PROTO_DIR / "config")
    ae = cfg.extensions.get("alert_engine", {})
    assert ae.get("enabled") is True
    assert ae.get("url", "").rstrip("/") == "http://localhost:8000"


# ── full prototype path: classifier -> dedup -> Alerter -> engine ────────────

def test_prototype_pipeline_delivers_alerts_to_engine(tmp_path):
    cfg = load_config(PROTO_DIR / "config")
    cfg.extensions["alert_engine"] = {"enabled": True, "url": ENGINE_URL, "timeout_s": 10}

    alerts = producers.prototype_alerts(camera_prefix=f"E2E_{RUN}_PROTO")
    assert {a.event_type for a in alerts} == {"unauth_access", "dog_attack"}

    in_q, stop = queue.Queue(), threading.Event()
    alerter = Alerter(in_q, stop, output_dir=str(tmp_path), config=cfg)
    assert alerter._alert_engine_client is not None, "Alerter did not create AlertEngineClient"
    alerter.start()
    for a in alerts:
        in_q.put(a)

    # 1) Engine received and stored each alert with the right pipeline
    for a in alerts:
        stored = wait_for_engine_alert(
            lambda e, a=a: e["camera_id"] == a.camera_id and e["pipeline"] == a.event_type
        )
        assert stored["involved_ids"] == [a.track_id]
        assert stored["zone_id"] == (a.zone_id or a.camera_id)

    stop.set()
    alerter.join(timeout=3)

    # 2) Prototype's local sinks still work alongside the engine
    jsonl = tmp_path / "alerts" / "alert_log.jsonl"
    lines = [json.loads(x) for x in jsonl.read_text().splitlines()]
    assert {x["alert_id"] for x in lines} == {a.alert_id for a in alerts}
    full = list((tmp_path / "alerts").glob("*/*.json"))
    assert len(full) == len(alerts)


def test_engine_tiers_prototype_alerts_per_seed_config(engine_config):
    """unauth_access is always MEDIUM; a 0.92 dog_attack is HIGH (>= 0.80)."""
    alerts = producers.prototype_alerts(camera_prefix=f"E2E_{RUN}_TIER")
    client = AlertEngineClient(base_url=ENGINE_URL, timeout=10)
    for a in alerts:
        r = requests.post(f"{ENGINE_URL}/events", json=client._map_to_raw_event(a), timeout=10)
        assert r.status_code == 200, r.text
        got = r.json()["alert"]
        assert got is not None, f"{a.event_type} conf={a.confidence} was dropped"
        rules = sorted(engine_config["tier_rules"][a.event_type], key=lambda x: -x[0])
        expected = next(t for m, t in rules if a.confidence >= m)
        assert got["tier"] == expected


def test_alert_engine_client_reports_acceptance(log_lines):
    """The prototype client must parse the engine's response as 'accepted'."""
    alert = producers.prototype_alerts(camera_prefix=f"E2E_{RUN}_CLIENT")[0]
    AlertEngineClient(base_url=ENGINE_URL, timeout=10)._send_sync(alert)
    text = "\n".join(log_lines)
    assert "Alert Engine accepted" in text, text[-2000:]
    assert "returned HTTP" not in text and "unreachable" not in text


def test_alert_engine_client_survives_engine_down(log_lines):
    """Fire-and-forget: an unreachable engine must not raise."""
    alert = producers.prototype_alerts(camera_prefix=f"E2E_{RUN}_DOWN")[0]
    AlertEngineClient(base_url="http://127.0.0.1:1", timeout=2)._send_sync(alert)
    assert "unreachable" in "\n".join(log_lines)


# ── dog-threat-detector standalone dispatch ──────────────────────────────────

def test_dog_detector_dispatch_reaches_engine():
    try:
        import detect_threat
    except (ImportError, OSError):
        producers.dog_detector_payload()  # installs the ultralytics stub
        import detect_threat

    before = {a["alert_id"] for a in engine_alerts()}
    t0 = time.time()
    detect_threat.send_alert_engine_event(
        f"{ENGINE_URL}/events", "dog_detector_standalone",
        dog_id=7, person_id=3, risk_score=88, conf=0.93,
    )
    elapsed = time.time() - t0
    stored = wait_for_engine_alert(
        lambda e: e["alert_id"] not in before
        and e["camera_id"] == "dog_detector_standalone"
        and e["pipeline"] == "dog_attack"
    )
    assert stored["involved_ids"] == [7, 3]
    # detect_threat uses a hard 1.0s timeout and swallows errors silently;
    # a slow engine would lose alerts without any log.
    assert elapsed < 1.0, f"engine took {elapsed:.2f}s, over the detector's 1s timeout"
