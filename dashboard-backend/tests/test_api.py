"""
Integration tests: real Postgres + real alert engine + the FastAPI app.
Events are POSTed to the alert engine exactly like the edge prototype does.
"""

from __future__ import annotations

import json
import os
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone

import httpx
import pytest

ENGINE = os.environ["ENGINE_URL"]
QDRANT = os.environ.get("QDRANT_URL", "http://127.0.0.1:56333")
RUN = uuid.uuid4().hex[:6].upper()


def post_event(pipeline: str, conf: float, camera: str, frame_ref: str | None = None,
               zone: str = "default") -> dict | None:
    r = httpx.post(f"{ENGINE}/events", timeout=30, json={
        "pipeline": pipeline, "raw_confidence": conf, "camera_id": camera, "zone_id": zone,
        "timestamp": datetime.now(timezone.utc).isoformat(), "frame_ref": frame_ref})
    assert r.status_code == 200, r.text
    return r.json()["alert"]


def forget_dismissal(camera: str) -> None:
    """
    A dismiss teaches the engine (Qdrant) to suppress similar alerts — by
    design. Undo it after the test so later tests' alerts are not suppressed.
    """
    import asyncio
    import asyncpg

    async def _drop_outbox():
        conn = await asyncpg.connect(host=os.environ["POSTGRES_HOST"], port=int(os.environ["POSTGRES_PORT"]),
                                     user="zaiguard", password="zaiguard_dev", database="zaiguard")
        await conn.execute("DELETE FROM outbox WHERE payload->>'camera_id' = $1", camera)
        await conn.close()

    def _drop_vectors():
        httpx.post(f"{QDRANT}/collections/dismissed_alerts/points/delete?wait=true", timeout=10,
                   json={"filter": {"must": [{"key": "camera_id", "match": {"value": camera}}]}})

    asyncio.run(_drop_outbox())
    _drop_vectors()
    time.sleep(6)            # outbox worker cycle: catch a write already in flight
    _drop_vectors()


def cam(name: str) -> str:
    return f"DASH_{RUN}_{name}"


@contextmanager
def session(client, username: str | None = None, password: str | None = None):
    """Temporarily act as another user (or anonymous) on the same TestClient —
    one client = one event loop, which the shared asyncpg pool requires."""
    saved = client.cookies.get("zg_session")
    client.cookies.clear()
    try:
        if username:
            r = client.post("/api/auth/login", json={"username": username, "password": password})
            assert r.status_code == 200, r.text
        yield client
    finally:
        client.cookies.clear()
        client.cookies.set("zg_session", saved)


# ── auth & roles ──────────────────────────────────────────────────────────────

def test_unauthenticated_requests_are_rejected(client):
    with session(client) as anon:
        for path in ("/api/overview", "/api/alerts", "/api/analytics/summary", "/api/settings"):
            assert anon.get(path).status_code == 401


def test_login_me_logout_and_wrong_password(client):
    with session(client) as c:
        assert c.post("/api/auth/login", json={"username": "admin", "password": "bad"}).status_code == 401
        assert c.post("/api/auth/login", json={"username": "ADMIN", "password": "zaiguard-admin"}).status_code == 200
        assert c.get("/api/auth/me").json()["role"] == "admin"
        c.post("/api/auth/logout")
        assert c.get("/api/auth/me").status_code == 401


def test_operator_cannot_change_settings_or_users(client):
    name = f"op_{RUN.lower()}"
    u = client.post("/api/users", json={"username": name, "password": "operator-pass", "role": "operator"})
    assert u.status_code == 201
    try:
        with session(client, name, "operator-pass") as op:
            assert op.get("/api/overview").status_code == 200
            assert op.put("/api/settings/thresholds", json=[]).status_code == 403
            assert op.get("/api/users").status_code == 403
            assert op.post("/api/rules", json={"camera_id": "x", "pipeline": "violence"}).status_code == 403
    finally:
        client.delete(f"/api/users/{u.json()['id']}")


def test_admin_cannot_lock_themselves_out(client):
    me = next(u for u in client.get("/api/users").json() if u["username"] == "admin")
    assert client.patch(f"/api/users/{me['id']}", json={"role": "operator"}).status_code == 400
    assert client.delete(f"/api/users/{me['id']}").status_code == 400


# ── alerts ────────────────────────────────────────────────────────────────────

def test_alert_list_filters_and_pagination(client):
    c = cam("LIST")
    ids = [post_event(p, 0.97, f"{c}_{i}")["alert_id"]
           for i, p in enumerate(["violence", "dog_attack", "accident"])]
    data = client.get("/api/alerts", params={"q": c, "size": 2}).json()
    assert data["total"] == 3 and len(data["items"]) == 2 and data["pages"] == 2
    page2 = client.get("/api/alerts", params={"q": c, "size": 2, "page": 2}).json()
    assert {a["alert_id"] for a in data["items"] + page2["items"]} == set(ids)
    only = client.get("/api/alerts", params={"q": c, "pipeline": "dog_attack"}).json()["items"]
    assert [a["pipeline"] for a in only] == ["dog_attack"]
    crit = client.get("/api/alerts", params={"q": c, "tier": "CRITICAL"}).json()["items"]
    assert all(a["tier"] == "CRITICAL" for a in crit) and crit
    item = data["items"][0]
    assert item["status"] == "pending" and item["pipeline_meta"]["label"]
    assert client.get("/api/alerts", params={"sort": "bogus"}).status_code == 422


def test_alert_detail_links_prototype_evidence_and_record(client, fake_prototype):
    a = post_event("dog_attack", 0.95, cam("EVIDENCE"), fake_prototype["frame_ref"])
    d = client.get(f"/api/alerts/{a['alert_id']}").json()
    assert d["media"]["prototype_alert_id"] == fake_prototype["prototype_alert_id"]
    assert d["media"]["snapshot_url"].endswith("/snapshot") and d["media"]["clip_type"] == "video/webm"
    assert d["prototype"]["extra"]["fl_threat_prob"] == 0.87
    assert d["engine"]["effective_threshold"] > 0
    snap = client.get(d["media"]["snapshot_url"])
    assert snap.status_code == 200 and snap.headers["content-type"] == "image/jpeg"
    clip = client.get(d["media"]["clip_url"])
    assert clip.status_code == 200 and clip.headers["content-type"] == "video/webm"
    assert client.get("/api/alerts/does-not-exist").status_code == 404


def test_alert_without_evidence_has_no_media(client):
    a = post_event("violence", 0.95, cam("NOMEDIA"))
    d = client.get(f"/api/alerts/{a['alert_id']}").json()
    assert d["media"]["snapshot_url"] is None and d["media"]["clip_url"] is None
    assert client.get(f"/api/media/alerts/{a['alert_id']}/snapshot").status_code == 404


def test_confirm_and_dismiss_round_trip_through_engine(client):
    a1 = post_event("violence", 0.96, cam("CONFIRM"))
    a2 = post_event("dog_attack", 0.96, cam("DISMISS"))
    try:
        r1 = client.post(f"/api/alerts/{a1['alert_id']}/feedback", json={"action": "confirm"})
        assert r1.status_code == 200 and r1.json()["alert"]["status"] == "confirmed"
        r2 = client.post(f"/api/alerts/{a2['alert_id']}/feedback", json={"action": "dismiss", "permanent": True})
        assert r2.status_code == 200 and r2.json()["alert"]["status"] == "dismissed"
        detail = client.get(f"/api/alerts/{a2['alert_id']}").json()
        assert [r["action"] for r in detail["review"]] == ["alert.dismiss"]
        rules = client.get("/api/rules").json()
        assert any(r["camera_id"] == cam("DISMISS") and r["expires_at"] is None for r in rules)
        assert client.post(f"/api/alerts/{a1['alert_id']}/feedback",
                           json={"action": "confirm", "permanent": True}).status_code == 422
        confirmed = client.get("/api/alerts", params={"q": cam("CONFIRM"), "status": "confirmed"}).json()
        assert confirmed["total"] == 1
    finally:
        forget_dismissal(cam("DISMISS"))


def test_csv_export(client):
    post_event("accident", 0.9, cam("CSV"))
    r = client.get("/api/alerts/export.csv", params={"q": cam("CSV")})
    lines = r.text.strip().splitlines()
    assert r.headers["content-type"].startswith("text/csv") and len(lines) == 2
    assert lines[0].startswith("alert_id,timestamp,pipeline")


# ── overview / cameras / system / meta ────────────────────────────────────────

def test_overview_shape(client):
    o = client.get("/api/overview").json()
    assert {"alerts_today", "pending", "open_urgent", "cameras_online", "cameras_total"} <= o["kpis"].keys()
    assert [l["id"] for l in o["pipeline_layers"]] == [
        "received", "1_threshold_gate", "3_dedup", "4a_exact_rules", "4b_semantic", "alert"]
    assert o["pipeline_layers"][0]["count"] >= o["pipeline_layers"][-1]["count"]


def test_cameras_merge_config_status_and_counts(client):
    data = client.get("/api/cameras").json()
    assert data["prototype_running"] is True
    by_id = {c["camera_id"]: c for c in data["cameras"]}
    assert by_id["test_cam"]["status"] == "connected" and by_id["test_cam"]["restricted_now"] is True
    assert by_id["test_cam"]["live"]["dog_count"] == 1 and by_id["test_cam"]["frame_url"]
    assert by_id["test_cam2"]["status"] == "offline" and by_id["test_cam2"]["source_kind"] == "rtsp"
    frame = client.get(by_id["test_cam"]["frame_url"])
    assert frame.status_code == 200 and frame.headers["cache-control"] == "no-store"
    assert client.get("/api/media/cameras/..%2F..%2Fsecret/frame.jpg").status_code == 404
    detail = client.get("/api/cameras/test_cam", params={"tz": "Asia/Kolkata"}).json()
    assert detail["allowed_windows"] == [] and "hourly" in detail
    assert client.get("/api/cameras/nope").status_code == 404


def test_pipelines_include_all_four_with_edge_flags(client):
    ps = {p["id"]: p for p in client.get("/api/meta/pipelines").json()}
    assert {"unauth_access", "dog_attack", "violence", "accident"} <= ps.keys()
    assert "trespassing" not in ps
    assert ps["violence"]["edge_enabled"] is True and ps["accident"]["edge_enabled"] is False


def test_system_health(client):
    h = client.get("/api/system/health").json()
    assert h["database"]["ok"] and h["engine"]["ok"] and h["backend"]["live_listener"] in (True, False)
    assert h["prototype"]["running"] is True


# ── analytics ─────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("path", [
    "/api/analytics/summary", "/api/analytics/timeseries?tz=Asia/Kolkata", "/api/analytics/breakdown",
    "/api/analytics/heatmap?kind=weekday_hour", "/api/analytics/heatmap?kind=camera_hour",
    "/api/analytics/funnel", "/api/analytics/drops", "/api/analytics/confidence?pipeline=violence",
    "/api/analytics/operators", "/api/analytics/suppression",
])
def test_analytics_endpoints_respond(client, path):
    for rng in ("24h", "7d"):
        sep = "&" if "?" in path else "?"
        r = client.get(f"{path}{sep}range={rng}")
        assert r.status_code == 200, r.text


def test_analytics_reflect_new_events(client):
    c = cam("ANALYTICS")
    before = client.get("/api/analytics/summary").json()["current"]
    post_event("violence", 0.95, c)
    post_event("violence", 0.95, c)          # duplicate -> dropped by layer 3
    post_event("violence", 0.05, c + "_LOW")  # below threshold -> dropped by layer 1
    after = client.get("/api/analytics/summary").json()["current"]
    assert after["alerts"] == before["alerts"] + 1
    assert after["events"] == before["events"] + 3 and after["dropped"] == before["dropped"] + 2
    funnel = client.get("/api/analytics/funnel").json()
    assert funnel["available"] and funnel["stages"][0]["count"] == after["events"]
    hm = client.get("/api/analytics/heatmap", params={"kind": "camera_hour"}).json()
    assert c in hm["y"]


def test_whatif_lower_threshold_never_reduces_passes(client):
    r = client.post("/api/analytics/whatif", json={"thresholds": {"violence": 0.01}}).json()
    assert r["available"]
    v = r["pipelines"]["violence"]
    assert v["pass_proposed"] >= v["pass_now"] and v["delta"] >= 0
    up = client.post("/api/analytics/whatif", json={"thresholds": {"violence": 0.99}}).json()
    assert up["pipelines"]["violence"]["delta"] <= 0
    assert client.post("/api/analytics/whatif", json={"thresholds": {"violence": 5}}).status_code == 422


# ── settings & rules ──────────────────────────────────────────────────────────

def test_threshold_edit_applies_to_engine_immediately(client):
    s = client.get("/api/settings").json()
    acc = next(p for p in s["pipelines"] if p["pipeline"] == "accident")
    original = {k: acc[k] for k in ("pipeline", "base_threshold", "dedup_ttl_seconds", "escalation_delta")}
    try:
        r = client.put("/api/settings/thresholds", json=[{**original, "base_threshold": 0.31}])
        assert r.status_code == 200 and r.json()["engine_reloaded"] is True
        engine_cfg = httpx.get(f"{ENGINE}/config").json()
        assert engine_cfg["thresholds"]["accident"]["base_threshold"] == 0.31
        changes = client.get("/api/settings").json()["changes"]
        assert changes[0]["action"] == "settings.thresholds" and changes[0]["username"] == "admin"
    finally:
        client.put("/api/settings/thresholds", json=[original])


def test_settings_validation(client):
    bad = [{"pipeline": "violence", "base_threshold": 1.5, "dedup_ttl_seconds": 45, "escalation_delta": 0.1}]
    assert client.put("/api/settings/thresholds", json=bad).status_code == 422
    overlap = [{"hour_start": 0, "hour_end": 10, "multiplier": 1}, {"hour_start": 10, "hour_end": 23, "multiplier": 1}]
    assert client.put("/api/settings/time-multipliers", json=overlap).status_code == 422
    dup = {"pipeline": "violence", "rules": [{"min_confidence": 0.8, "tier": "HIGH"},
                                             {"min_confidence": 0.8, "tier": "LOW"}]}
    assert client.put("/api/settings/tiers", json=dup).status_code == 422
    assert client.delete("/api/settings/zones/default").status_code == 400


def test_tier_and_zone_edits_round_trip(client):
    s = client.get("/api/settings").json()
    original = next(p for p in s["pipelines"] if p["pipeline"] == "accident")["tiers"]
    try:
        r = client.put("/api/settings/tiers", json={"pipeline": "accident", "rules": [
            {"min_confidence": 0.95, "tier": "CRITICAL"}, {"min_confidence": 0.7, "tier": "MEDIUM"}]})
        assert r.status_code == 200
        a = post_event("accident", 0.97, cam("TIER"))
        assert a["tier"] == "CRITICAL"
    finally:
        client.put("/api/settings/tiers", json={"pipeline": "accident", "rules": original})
    zid = f"zone_{RUN.lower()}"
    assert client.put("/api/settings/zones", json=[{"zone_id": zid, "zone_label": "Test", "risk_multiplier": 0.9}]).status_code == 200
    assert any(z["zone_id"] == zid for z in client.get("/api/settings").json()["zones"])
    assert client.delete(f"/api/settings/zones/{zid}").status_code == 200


def test_manual_rule_suppresses_then_expires(client):
    c = cam("RULE")
    rule = client.post("/api/rules", json={"camera_id": c, "pipeline": "violence", "expires_in_hours": 1})
    assert rule.status_code == 201 and rule.json()["active"]
    assert post_event("violence", 0.97, c) is None                 # suppressed by layer 4A
    exp = client.post(f"/api/rules/{rule.json()['id']}/expire").json()
    assert exp["active"] is False
    # new zone -> new burst-dedup key, so only the (now expired) rule could stop it
    assert post_event("violence", 0.97, c, zone="zone_b") is not None
    assert client.delete(f"/api/rules/{rule.json()['id']}").status_code == 204
    assert client.delete("/api/rules/not-a-uuid").status_code == 422


# ── real-time ─────────────────────────────────────────────────────────────────

def test_websocket_pushes_new_alerts_and_reviews(client):
    token = client.cookies.get("zg_session")
    with client.websocket_connect("/ws/events", headers={"cookie": f"zg_session={token}"}) as ws:
        assert json.loads(ws.receive_text())["type"] == "hello"
        a = post_event("violence", 0.97, cam("LIVE"))
        msg = _wait_for(ws, lambda m: m.get("type") == "alert.created" and m["alert"]["alert_id"] == a["alert_id"])
        assert msg["alert"]["tier"] == "CRITICAL"
        client.post(f"/api/alerts/{a['alert_id']}/feedback", json={"action": "confirm"})
        upd = _wait_for(ws, lambda m: m.get("type") == "alert.updated" and m["alert"]["alert_id"] == a["alert_id"])
        assert upd["alert"]["operator_action"] == "confirmed"


def test_websocket_rejects_anonymous(client):
    from starlette.websockets import WebSocketDisconnect
    with session(client) as anon, pytest.raises(WebSocketDisconnect):
        with anon.websocket_connect("/ws/events") as ws:
            ws.receive_text()


def _wait_for(ws, pred, limit: int = 50) -> dict:
    for _ in range(limit):
        m = json.loads(ws.receive_text())
        if pred(m):
            return m
    raise AssertionError("expected websocket message never arrived")
