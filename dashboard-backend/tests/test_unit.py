"""Unit tests — no database or services needed."""

from __future__ import annotations

import time
from datetime import timedelta

import pytest
from fastapi import HTTPException

from app.filters import Where, alert_where, display_tz, time_range
from app.prototype import Prototype, safe_join
from app.registry import describe
from app.routers.analytics import WhatIfIn, _sankey, _stages, simulate, time_multiplier
from app.security import (
    CurrentUser,
    LoginRateLimiter,
    decode_token,
    hash_password,
    issue_token,
    verify_password,
)
from app.settings import Settings


def test_password_hashing_roundtrip():
    h = hash_password("s3cret-pass")
    assert h != "s3cret-pass" and verify_password(h, "s3cret-pass")
    assert not verify_password(h, "wrong") and not verify_password("not-a-hash", "x")


def test_session_token_roundtrip_and_tamper():
    s = Settings(jwt_secret="k1")
    tok = issue_token(CurrentUser(7, "ana", "operator", "Ana"), s)
    u = decode_token(tok, s)
    assert (u.id, u.username, u.role, u.is_admin) == (7, "ana", "operator", False)
    assert decode_token(tok, Settings(jwt_secret="other")) is None
    assert decode_token(tok + "x", s) is None


def test_rate_limiter_blocks_after_limit():
    rl = LoginRateLimiter(limit=3, window_s=60)
    for _ in range(3):
        assert not rl.blocked("k")
        rl.fail("k")
    assert rl.blocked("k")
    rl.reset("k")
    assert not rl.blocked("k")


def test_registry_known_and_unknown_pipelines():
    assert describe("dog_attack")["icon"] == "dog"
    assert describe("accident")["prototype_event"] == "road_accident"
    g = describe("fire_smoke")
    assert g["icon"] == "generic" and g["label"] == "Fire smoke"


def test_frame_ref_parsing_and_path_safety(tmp_path):
    assert Prototype.parse_frame_ref("clips/2026-10-15/1b2c3d4e-aaaa/snapshot.jpg") == ("2026-10-15", "1b2c3d4e-aaaa")
    assert Prototype.parse_frame_ref("clips\\2026-10-15\\abcdef12\\snapshot.jpg") == ("2026-10-15", "abcdef12")
    assert Prototype.parse_frame_ref("/clips/pipeline_test.mp4") is None
    assert Prototype.parse_frame_ref(None) is None
    assert safe_join(tmp_path, "a", "b.jpg") == (tmp_path / "a" / "b.jpg").resolve()
    assert safe_join(tmp_path, "..", "etc", "passwd") is None


def test_prototype_config_env_expansion_and_flags(tmp_path, monkeypatch):
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "cameras.yaml").write_text(
        "cameras:\n  - {camera_id: c1, source: '${CAM_SRC:device:0}'}\n  - {camera_id: c2, source: 'rtsp://h'}\n")
    (tmp_path / "config" / "thresholds.yaml").write_text(
        "extensions:\n  classifiers:\n    violence: {enabled: true}\n    dog_attack: {enabled: false}\n")
    p = Prototype(Settings(prototype_dir=tmp_path))
    cams = p.cameras()
    assert [c["source_kind"] for c in cams] == ["webcam", "rtsp"]
    assert cams[0]["restricted"] is False                       # no schedule entry
    monkeypatch.setenv("CAM_SRC", "rtsp://cam")
    assert p.cameras()[0]["source_kind"] == "rtsp"
    flags = p.classifier_flags()
    assert flags["violence"] is True and flags["dog_attack"] is False and flags["unauth_access"] is True
    assert p.status()["running"] is False                       # no status file


def test_engine_client_sends_api_key_only_when_set():
    from app.engine_client import EngineClient
    assert EngineClient(Settings(engine_api_key="k1"))._http.headers["X-API-Key"] == "k1"
    assert "X-API-Key" not in EngineClient(Settings(engine_api_key=""))._http.headers


def test_time_range_presets_and_validation():
    tr = time_range("7d", None, None)
    assert tr.span == timedelta(days=7) and tr.bucket() == timedelta(hours=6)
    assert time_range("1h", None, None).bucket_label() == "5 minutes"
    with pytest.raises(HTTPException):
        time_range("2y", None, None)
    with pytest.raises(HTTPException):
        time_range("24h", "2026-10-15T10:00:00Z", "2026-10-15T09:00:00Z")
    with pytest.raises(HTTPException):
        display_tz("Mars/Olympus")
    assert display_tz("Asia/Kolkata") == "Asia/Kolkata"


def test_rolling_ranges_allow_clock_skew_but_chosen_ends_are_exact():
    for tr in (time_range("24h", None, None), time_range("24h", "2026-01-01T00:00:00Z", None)):
        assert tr.until - tr.end == timedelta(minutes=1)
    fixed = time_range("24h", "2026-10-15T09:00:00Z", "2026-10-15T10:00:00Z")
    assert fixed.until == fixed.end
    rolling = time_range("24h", None, None)
    assert rolling.span == timedelta(hours=24)                  # span/buckets unchanged
    assert alert_where(rolling).args[1] == rolling.until


def test_where_builder_numbers_parameters():
    w = alert_where(None, pipeline="violence,dog_attack", tier="critical", status="pending", q="cam")
    assert w.sql().count("$") == 6 and "operator_action IS NULL" in w.sql()
    assert w.args[0] == ["violence", "dog_attack"] and w.args[1] == ["CRITICAL"]
    with pytest.raises(HTTPException):
        alert_where(None, status="bogus")
    assert Where().sql() == ""


def test_whatif_simulation_math():
    windows = [{"hour_start": 0, "hour_end": 11, "multiplier": 1.0},
               {"hour_start": 12, "hour_end": 23, "multiplier": 1.2}]
    assert time_multiplier(13, windows) == 1.2 and time_multiplier(5, []) == 1.0
    events = [
        {"pipeline": "violence", "zone_id": "default", "hour_of_day": 3, "raw_confidence": 0.75, "outcome": "alert"},
        {"pipeline": "violence", "zone_id": "default", "hour_of_day": 13, "raw_confidence": 0.80, "outcome": "dropped"},
        {"pipeline": "violence", "zone_id": "vip", "hour_of_day": 3, "raw_confidence": 0.60, "outcome": "dropped"},
        {"pipeline": "unknown", "zone_id": "default", "hour_of_day": 3, "raw_confidence": 0.99, "outcome": "alert"},
    ]
    base, zones = {"violence": 0.72}, {"vip": 0.8}
    out = simulate(events, base, zones, windows, WhatIfIn(thresholds={"violence": 0.65}))
    v = out["violence"]
    # now: .75>=.72 ✓, .80>=.864 ✗, .60>=.576 ✓  -> 2 ; proposed .65: ✓, .80>=.78 ✓, .60>=.52 ✓ -> 3
    assert (v["events"], v["pass_now"], v["pass_proposed"], v["delta"], v["estimated_alerts"]) == (3, 2, 3, 1, 2)
    assert "unknown" not in out


def test_funnel_stages_and_sankey_conserve_counts():
    c = {"1_threshold_gate": 10, "3_dedup": 5, "4a_exact_rules": 2, "4b_semantic": 1, "alert": 7}
    stages = _stages(c)
    assert stages[0]["count"] == 25 and stages[-1]["count"] == 7
    assert stages[4]["passed"] == 7
    s = _sankey(c, {"CRITICAL": 2, "MEDIUM": 5})
    out_of_received = sum(l["value"] for l in s["links"] if l["source"] == "Events received")
    assert out_of_received == 25
    assert sum(l["value"] for l in s["links"] if l["source"] == "Alerts raised") == 7
