"""
e2e_tests/test_engine_api.py — Stage 3: Alert Engine integration tests.

Runs against a LIVE alert engine (uvicorn) wired to real Postgres/TimescaleDB,
Redis and Qdrant from docker-compose.e2e.yml — a freshly initialised stack, so
this also proves the engine's db/init scripts work on a clean install.

Started by run_all_tests.py, which exports the engine URL and ports.
Runs in the alert engine's virtualenv (httpx, asyncpg, redis available).
"""

from __future__ import annotations

import asyncio
import time
import uuid
from datetime import datetime, timezone

import asyncpg
import httpx
import pytest
import redis

from _env import ENGINE_URL, PG_PORT, QDRANT_PORT, REDIS_PORT

RUN = uuid.uuid4().hex[:6].upper()
PG_DSN = f"postgresql://zaiguard:zaiguard_dev@127.0.0.1:{PG_PORT}/zaiguard"

# Expected tier for a 0.99-confidence event, from db/init/seed.sql
EXPECTED_TOP_TIER = {
    "violence": "CRITICAL",
    "dog_attack": "HIGH",
    "unauth_access": "MEDIUM",
    "accident": "HIGH",
}


# ── helpers ──────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def api() -> httpx.Client:
    with httpx.Client(base_url=ENGINE_URL, timeout=60) as c:
        yield c


def cam(name: str) -> str:
    return f"E2E_{RUN}_{name}"


def event(pipeline: str, camera_id: str, conf: float, **extra) -> dict:
    return {
        "pipeline": pipeline,
        "raw_confidence": conf,
        "camera_id": camera_id,
        "zone_id": "default",
        "zone_label": "E2E Zone",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "involved_ids": [1],
        "pipeline_features": {"source": "e2e"},
        **extra,
    }


def post_event(api: httpx.Client, payload: dict) -> dict | None:
    r = api.post("/events", json=payload)
    assert r.status_code == 200, f"/events -> {r.status_code}: {r.text[:500]}"
    time.sleep(0.01)  # distinct timestamps -> distinct alert_ids
    return r.json()["alert"]


def sql(query: str, *args):
    async def _run():
        conn = await asyncpg.connect(PG_DSN)
        try:
            return await conn.fetch(query, *args)
        finally:
            await conn.close()
    return asyncio.run(_run())


def redis_client() -> redis.Redis:
    return redis.Redis(host="127.0.0.1", port=REDIS_PORT, decode_responses=True)


def forget_dismissal(camera: str) -> None:
    """Undo what a dismissal taught the engine (outbox row + Qdrant vectors) so
    later stages are not affected by this test's 'dismissed' pattern."""
    sql("DELETE FROM outbox WHERE payload->>'camera_id' = $1", camera)
    for _ in range(2):
        httpx.post(f"http://127.0.0.1:{QDRANT_PORT}/collections/dismissed_alerts/points/delete?wait=true",
                   json={"filter": {"must": [{"key": "camera_id", "match": {"value": camera}}]}}, timeout=10)
        time.sleep(6)          # catch an outbox write already in flight


# ── service / database health ────────────────────────────────────────────────

def test_health_all_dependencies_up(api):
    r = api.get("/health")
    assert r.status_code == 200, r.text
    assert r.json()["services"] and all(r.json()["services"].values())


@pytest.mark.parametrize("table", [
    "threshold_config", "time_multiplier_config", "zone_config", "tier_config",
    "suppression_similarity_config", "suppression_rules", "alert_log", "outbox",
])
def test_fresh_database_has_table(table):
    rows = sql("SELECT to_regclass($1) AS t", f"public.{table}")
    assert rows[0]["t"] is not None, f"table {table} was not created by db/init"


def test_alert_log_is_timescale_hypertable():
    rows = sql("SELECT hypertable_name FROM timescaledb_information.hypertables")
    assert "alert_log" in {r["hypertable_name"] for r in rows}, \
        "create_hypertable('alert_log') failed during db/init"


def test_seed_data_loaded():
    for table in ("threshold_config", "tier_config", "zone_config",
                  "time_multiplier_config", "suppression_similarity_config"):
        n = sql(f"SELECT COUNT(*) AS n FROM {table}")[0]["n"]
        assert n > 0, f"{table} is empty — seed.sql did not run"


def test_config_endpoint_lists_all_pipelines(api):
    r = api.get("/config")
    assert r.status_code == 200
    thresholds = r.json()["thresholds"]
    for p in EXPECTED_TOP_TIER:
        assert p in thresholds, f"/config has no thresholds for {p}"


def test_config_reload(api):
    r = api.put("/config/reload")
    assert r.status_code == 200 and r.json()["status"] == "reloaded"


# ── layer behaviour through the HTTP API ─────────────────────────────────────

@pytest.mark.parametrize("pipeline,tier", list(EXPECTED_TOP_TIER.items()))
def test_high_confidence_event_produces_alert_with_tier(api, pipeline, tier):
    alert = post_event(api, event(pipeline, cam(f"HIGH_{pipeline}"), 0.99))
    assert alert is not None, f"{pipeline} @0.99 was dropped"
    assert alert["pipeline"] == pipeline
    assert alert["tier"] == tier
    assert len(alert["alert_id"]) == 32


@pytest.mark.parametrize("pipeline", list(EXPECTED_TOP_TIER))
def test_low_confidence_event_dropped_by_threshold_gate(api, pipeline):
    assert post_event(api, event(pipeline, cam(f"LOW_{pipeline}"), 0.20)) is None


def test_burst_duplicate_is_deduplicated(api):
    c = cam("DEDUP")
    assert post_event(api, event("violence", c, 0.95)) is not None
    assert post_event(api, event("violence", c, 0.95)) is None


def test_confidence_escalation_re_alerts(api):
    c = cam("ESCALATE")
    first = post_event(api, event("dog_attack", c, 0.80))
    assert first is not None
    assert post_event(api, event("dog_attack", c, 0.81)) is None      # small rise: dup
    escalated = post_event(api, event("dog_attack", c, 0.99))         # +0.19: escalation
    assert escalated is not None and escalated["alert_id"] != first["alert_id"]


def test_alert_persisted_in_alert_log(api):
    alert = post_event(api, event("accident", cam("PERSIST"), 0.97))
    rows = sql("SELECT pipeline, tier, camera_id FROM alert_log WHERE alert_id = $1",
               alert["alert_id"])
    assert len(rows) == 1
    assert rows[0]["pipeline"] == "accident" and rows[0]["tier"] == alert["tier"]


# ── GET /alerts (new in this engine version) ─────────────────────────────────

def test_recent_alerts_json_contains_new_alert(api):
    alert = post_event(api, event("violence", cam("FEED"), 0.97))
    r = api.get("/alerts", params={"limit": 200, "format": "json"})
    assert r.status_code == 200
    body = r.json()
    assert body["count"] == len(body["alerts"])
    assert alert["alert_id"] in {a["alert_id"] for a in body["alerts"]}


def test_recent_alerts_text_and_html(api):
    t = api.get("/alerts", params={"format": "text"})
    assert t.status_code == 200 and t.headers["content-type"].startswith("text/plain")
    assert "RECENTLY GENERATED ALERTS" in t.text
    h = api.get("/alerts", headers={"accept": "text/html"})
    assert h.status_code == 200 and "<table>" in h.text


# ── operator feedback loop ───────────────────────────────────────────────────

def test_feedback_confirm_marks_alert_and_clears_dedup(api):
    c = cam("CONFIRM")
    alert = post_event(api, event("violence", c, 0.95))
    r = api.post("/feedback", json={"alert_id": alert["alert_id"], "action": "confirm"})
    assert r.status_code == 200, r.text
    rows = sql("SELECT operator_action FROM alert_log WHERE alert_id = $1", alert["alert_id"])
    assert rows[0]["operator_action"] == "confirmed"
    # dedup key cleared -> the ongoing incident alerts again
    assert post_event(api, event("violence", c, 0.95)) is not None


def test_feedback_dismiss_creates_rule_and_suppresses(api):
    c = cam("DISMISS")
    alert = post_event(api, event("unauth_access", c, 0.99))
    try:
        r = api.post("/feedback", json={"alert_id": alert["alert_id"],
                                        "action": "dismiss", "permanent": True})
        assert r.status_code == 200, r.text
        rules = sql("SELECT pipeline FROM suppression_rules WHERE camera_id = $1", c)
        assert [x["pipeline"] for x in rules] == ["unauth_access"]

        # Remove the burst-dedup key so the next drop can only come from Layer 4A
        redis_client().delete(f"{c}:default:unauth_access")
        assert post_event(api, event("unauth_access", c, 0.99)) is None
    finally:
        forget_dismissal(c)


def test_outbox_worker_embeds_dismissed_alert(api):
    """Dismiss writes an outbox row; the background worker must process it."""
    alert = post_event(api, event("accident", cam("OUTBOX"), 0.97))
    try:
        r = api.post("/feedback", json={"alert_id": alert["alert_id"], "action": "dismiss"})
        assert r.status_code == 200, r.text
        deadline = time.time() + 30
        while time.time() < deadline:
            rows = sql("SELECT processed_at, failed_attempts, last_error FROM outbox "
                       "WHERE payload->>'alert_id' = $1", alert["alert_id"])
            if rows and rows[0]["processed_at"] is not None:
                return
            time.sleep(1)
        pytest.fail(f"outbox row not processed within 30s: {rows}")
    finally:
        forget_dismissal(cam("OUTBOX"))


# ── input validation ─────────────────────────────────────────────────────────

@pytest.mark.parametrize("bad", [
    {"pipeline": "fire"},
    {"pipeline": "not_a_pipeline"},
    {"raw_confidence": 1.5},
    {"camera_id": ""},
])
def test_invalid_events_rejected_with_422(api, bad):
    r = api.post("/events", json={**event("violence", cam("BAD"), 0.9), **bad})
    assert r.status_code == 422


def test_feedback_for_unknown_alert_is_404(api):
    r = api.post("/feedback", json={"alert_id": "0" * 32, "action": "confirm"})
    assert r.status_code == 404
