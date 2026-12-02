"""
Analytics. Every endpoint takes the same time range (range=24h|7d|… or
from/to), an optional pipeline filter and the viewer's timezone.

  summary        headline numbers + change vs the previous period
  timeseries     alerts by tier and events in/dropped per time bucket
  breakdown      by pipeline, tier, review status, camera
  heatmap        weekday×hour or camera×hour density
  funnel         event flow through the 5 engine layers (Sankey)
  drops          drop reasons over time
  confidence     confidence histograms vs the threshold
  operators      precision, time-to-acknowledge, backlog, per-operator
  suppression    rule vs semantic suppression, similarity distribution
  whatif         re-run the sensitivity gate on past events with new settings
"""

from __future__ import annotations

from collections import defaultdict
from datetime import timedelta

import asyncpg
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from app.db import get_pool, row, rows
from app.filters import TimeRange, Where, display_tz, time_range
from app.registry import HIDDEN, describe
from app.security import CurrentUser, current_user

router = APIRouter(prefix="/analytics", tags=["analytics"])
TIERS = ["CRITICAL", "HIGH", "MEDIUM", "LOW"]
LAYER_LABELS = {"1_threshold_gate": "Sensitivity gate", "3_dedup": "Burst de-duplication",
                "4a_exact_rules": "Rule suppression", "4b_semantic": "Semantic suppression"}


async def has_event_log(pool: asyncpg.Pool) -> bool:
    return bool(await pool.fetchval("SELECT to_regclass('public.event_log') IS NOT NULL"))


def _alerts(tr: TimeRange, pipeline: str | None) -> Where:
    w = Where().add("timestamp >= ?", tr.start).add("timestamp <= ?", tr.until)
    if pipeline:
        w.add("pipeline = ANY(?)", pipeline.split(","))
    return w


def _events(tr: TimeRange, pipeline: str | None) -> Where:
    w = Where().add("received_at >= ?", tr.start).add("received_at <= ?", tr.until)
    if pipeline:
        w.add("pipeline = ANY(?)", pipeline.split(","))
    return w


async def _summary(pool: asyncpg.Pool, tr: TimeRange, pipeline: str | None, events: bool) -> dict:
    w = _alerts(tr, pipeline)
    a = await pool.fetchrow(f"""
        SELECT COUNT(*) AS alerts,
               COUNT(*) FILTER (WHERE tier='CRITICAL') AS critical,
               COUNT(*) FILTER (WHERE tier='HIGH') AS high,
               COUNT(*) FILTER (WHERE operator_action='confirmed') AS confirmed,
               COUNT(*) FILTER (WHERE operator_action='dismissed') AS dismissed,
               COUNT(*) FILTER (WHERE operator_action IS NULL) AS pending,
               AVG(EXTRACT(EPOCH FROM action_at - timestamp)) FILTER (WHERE action_at IS NOT NULL) AS mtta_s,
               PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY EXTRACT(EPOCH FROM action_at - timestamp))
                   FILTER (WHERE action_at IS NOT NULL) AS mtta_p50_s,
               AVG(effective_conf) AS avg_confidence,
               COUNT(DISTINCT camera_id) AS cameras
        FROM alert_log {w.sql()}""", *w.args)
    out = row(a)
    reviewed = (out["confirmed"] or 0) + (out["dismissed"] or 0)
    out["precision"] = round(out["confirmed"] / reviewed, 4) if reviewed else None
    out["false_positive_rate"] = round(out["dismissed"] / reviewed, 4) if reviewed else None
    if events:
        we = _events(tr, pipeline)
        e = await pool.fetchrow(f"""
            SELECT COUNT(*) AS events,
                   COUNT(*) FILTER (WHERE outcome='dropped') AS dropped,
                   COUNT(*) FILTER (WHERE is_escalation) AS escalations
            FROM event_log {we.sql()}""", *we.args)
        out.update(row(e))
        out["noise_reduction"] = round(out["dropped"] / out["events"], 4) if out["events"] else None
    return out


@router.get("/summary")
async def summary(tr: TimeRange = Depends(time_range), pipeline: str | None = None,
                  _: CurrentUser = Depends(current_user), pool: asyncpg.Pool = Depends(get_pool)):
    ev = await has_event_log(pool)
    cur = await _summary(pool, tr, pipeline, ev)
    prev = await _summary(pool, TimeRange(tr.start - tr.span, tr.start), pipeline, ev)
    return {"current": cur, "previous": prev, "has_event_log": ev,
            "range": {"from": tr.start.isoformat(), "to": tr.end.isoformat()}}


@router.get("/timeseries")
async def timeseries(tr: TimeRange = Depends(time_range), tz: str = Depends(display_tz),
                     pipeline: str | None = None, _: CurrentUser = Depends(current_user),
                     pool: asyncpg.Pool = Depends(get_pool)):
    bucket = tr.bucket()
    w = _alerts(tr, pipeline)
    n = len(w.args)
    alerts = await pool.fetch(
        f"SELECT time_bucket(${n+1}, timestamp, ${n+2}) AS t, tier, pipeline, COUNT(*) AS n "
        f"FROM alert_log {w.sql()} GROUP BY 1,2,3 ORDER BY 1", *w.args, bucket, tz)
    events = []
    if await has_event_log(pool):
        we = _events(tr, pipeline)
        m = len(we.args)
        events = await pool.fetch(
            f"SELECT time_bucket(${m+1}, received_at, ${m+2}) AS t, "
            f"COUNT(*) AS received, COUNT(*) FILTER (WHERE outcome='dropped') AS dropped "
            f"FROM event_log {we.sql()} GROUP BY 1 ORDER BY 1", *we.args, bucket, tz)
    return {"bucket": tr.bucket_label(), "alerts": rows(alerts), "events": rows(events)}


@router.get("/breakdown")
async def breakdown(tr: TimeRange = Depends(time_range), pipeline: str | None = None,
                    _: CurrentUser = Depends(current_user), pool: asyncpg.Pool = Depends(get_pool)):
    w = _alerts(tr, pipeline)
    by_pipeline = await pool.fetch(
        f"SELECT pipeline, tier, COUNT(*) AS n FROM alert_log {w.sql()} GROUP BY 1,2", *w.args)
    by_camera = await pool.fetch(f"""
        SELECT camera_id, COUNT(*) AS alerts,
               COUNT(*) FILTER (WHERE operator_action='confirmed') AS confirmed,
               COUNT(*) FILTER (WHERE operator_action='dismissed') AS dismissed,
               COUNT(*) FILTER (WHERE operator_action IS NULL) AS pending,
               MODE() WITHIN GROUP (ORDER BY pipeline) AS top_pipeline
        FROM alert_log {w.sql()} GROUP BY 1 ORDER BY 2 DESC LIMIT 50""", *w.args)
    by_status = await pool.fetch(
        f"SELECT COALESCE(operator_action,'pending') AS status, COUNT(*) AS n FROM alert_log {w.sql()} GROUP BY 1",
        *w.args)
    pipes: dict[str, dict] = defaultdict(lambda: {t: 0 for t in TIERS})
    for r in by_pipeline:
        pipes[r["pipeline"]][r["tier"]] = r["n"]
    cams = []
    for r in rows(by_camera):
        reviewed = r["confirmed"] + r["dismissed"]
        r["false_positive_rate"] = round(r["dismissed"] / reviewed, 4) if reviewed else None
        cams.append(r)
    return {
        "by_pipeline": [{"pipeline": p, "meta": describe(p), "tiers": t, "total": sum(t.values())}
                        for p, t in sorted(pipes.items(), key=lambda x: -sum(x[1].values()))],
        "by_tier": {t: sum(p[t] for p in pipes.values()) for t in TIERS},
        "by_status": {r["status"]: r["n"] for r in by_status},
        "by_camera": cams,
    }


@router.get("/heatmap")
async def heatmap(kind: str = "weekday_hour", tr: TimeRange = Depends(time_range),
                  tz: str = Depends(display_tz), pipeline: str | None = None,
                  _: CurrentUser = Depends(current_user), pool: asyncpg.Pool = Depends(get_pool)):
    w = _alerts(tr, pipeline)
    n = len(w.args)
    hour = f"EXTRACT(HOUR FROM timestamp AT TIME ZONE ${n+1})::int"
    if kind == "weekday_hour":
        y = f"EXTRACT(ISODOW FROM timestamp AT TIME ZONE ${n+1})::int - 1"
    elif kind == "camera_hour":
        y = "camera_id"
    else:
        raise HTTPException(422, "kind must be weekday_hour or camera_hour")
    recs = await pool.fetch(f"SELECT {hour} AS x, {y} AS y, COUNT(*) AS n FROM alert_log {w.sql()} "
                            f"GROUP BY 1, 2", *w.args, tz)
    cells = rows(recs)
    y_labels = (["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"] if kind == "weekday_hour"
                else sorted({c["y"] for c in cells}))
    return {"kind": kind, "x": list(range(24)), "y": y_labels, "cells": cells,
            "max": max((c["n"] for c in cells), default=0)}


@router.get("/funnel")
async def funnel(tr: TimeRange = Depends(time_range), pipeline: str | None = None,
                 _: CurrentUser = Depends(current_user), pool: asyncpg.Pool = Depends(get_pool)):
    if not await has_event_log(pool):
        return {"available": False}
    we = _events(tr, pipeline)
    recs = await pool.fetch(
        f"SELECT pipeline, COALESCE(drop_layer, outcome) AS k, COUNT(*) AS n FROM event_log {we.sql()} "
        "GROUP BY 1, 2", *we.args)
    wa = _alerts(tr, pipeline)
    tiers = {r["tier"]: r["n"] for r in await pool.fetch(
        f"SELECT tier, COUNT(*) AS n FROM alert_log {wa.sql()} GROUP BY 1", *wa.args)}
    total: dict[str, int] = defaultdict(int)
    per_pipeline: dict[str, dict] = defaultdict(lambda: defaultdict(int))
    for r in recs:
        total[r["k"]] += r["n"]
        per_pipeline[r["pipeline"]][r["k"]] += r["n"]
    return {"available": True, "stages": _stages(total), "tiers": tiers,
            "sankey": _sankey(total, tiers),
            "per_pipeline": [{"pipeline": p, "meta": describe(p), "stages": _stages(c)}
                             for p, c in per_pipeline.items() if p not in HIDDEN]}


def _stages(c: dict) -> list[dict]:
    received = sum(c.values())
    remaining, out = received, [{"id": "received", "label": "Events received", "count": received}]
    for layer in ("1_threshold_gate", "3_dedup", "4a_exact_rules", "4b_semantic"):
        dropped = c.get(layer, 0)
        remaining -= dropped
        out.append({"id": layer, "label": LAYER_LABELS[layer], "dropped": dropped, "passed": remaining})
    out.append({"id": "alert", "label": "Alerts raised", "count": c.get("alert", 0)})
    return out


def _sankey(c: dict, tiers: dict) -> dict:
    nodes = ["Events received", "Passed sensitivity", "Passed de-dup", "Passed rules",
             "Alerts raised", "Below threshold", "Duplicates", "Rule-suppressed", "Pattern-suppressed"]
    received = sum(c.values())
    p1 = received - c.get("1_threshold_gate", 0)
    p3 = p1 - c.get("3_dedup", 0)
    p4 = p3 - c.get("4a_exact_rules", 0)
    links = [
        ("Events received", "Below threshold", c.get("1_threshold_gate", 0)),
        ("Events received", "Passed sensitivity", p1),
        ("Passed sensitivity", "Duplicates", c.get("3_dedup", 0)),
        ("Passed sensitivity", "Passed de-dup", p3),
        ("Passed de-dup", "Rule-suppressed", c.get("4a_exact_rules", 0)),
        ("Passed de-dup", "Passed rules", p4),
        ("Passed rules", "Pattern-suppressed", c.get("4b_semantic", 0)),
        ("Passed rules", "Alerts raised", c.get("alert", 0)),
    ]
    for t in TIERS:
        if tiers.get(t):
            nodes.append(t)
            links.append(("Alerts raised", t, tiers[t]))
    return {"nodes": [{"name": n} for n in nodes],
            "links": [{"source": s, "target": t, "value": v} for s, t, v in links if v > 0]}


@router.get("/drops")
async def drops(tr: TimeRange = Depends(time_range), tz: str = Depends(display_tz),
                pipeline: str | None = None, _: CurrentUser = Depends(current_user),
                pool: asyncpg.Pool = Depends(get_pool)):
    if not await has_event_log(pool):
        return {"bucket": tr.bucket_label(), "series": []}
    we = _events(tr, pipeline).add("outcome = ?", "dropped")
    m = len(we.args)
    recs = await pool.fetch(
        f"SELECT time_bucket(${m+1}, received_at, ${m+2}) AS t, drop_layer AS layer, COUNT(*) AS n "
        f"FROM event_log {we.sql()} GROUP BY 1, 2 ORDER BY 1", *we.args, tr.bucket(), tz)
    return {"bucket": tr.bucket_label(), "labels": LAYER_LABELS, "series": rows(recs)}


@router.get("/confidence")
async def confidence(pipeline: str, tr: TimeRange = Depends(time_range), bins: int = 20,
                     _: CurrentUser = Depends(current_user), pool: asyncpg.Pool = Depends(get_pool)):
    bins = max(5, min(bins, 50))
    base = await pool.fetchval("SELECT base_threshold FROM threshold_config WHERE pipeline=$1", pipeline)
    if await has_event_log(pool):
        we = _events(tr, pipeline)
        m = len(we.args)
        recs = await pool.fetch(
            f"SELECT LEAST(width_bucket(raw_confidence, 0, 1, ${m+1}), ${m+1}) AS b, outcome, "
            f"COALESCE(drop_layer,'alert') AS layer, COUNT(*) AS n "
            f"FROM event_log {we.sql()} GROUP BY 1,2,3", *we.args, bins)
        thr = await pool.fetchrow(
            f"SELECT MIN(effective_threshold) AS lo, MAX(effective_threshold) AS hi FROM event_log {we.sql()}",
            *we.args)
        source = "event_log"
    else:
        wa = _alerts(tr, pipeline)
        m = len(wa.args)
        recs = await pool.fetch(
            f"SELECT LEAST(width_bucket(raw_confidence, 0, 1, ${m+1}), ${m+1}) AS b, 'alert' AS outcome, "
            f"'alert' AS layer, COUNT(*) AS n FROM alert_log {wa.sql()} GROUP BY 1,2,3", *wa.args, bins)
        thr, source = None, "alert_log"
    hist = [{"from": round(i / bins, 3), "to": round((i + 1) / bins, 3), "alert": 0,
             "below_threshold": 0, "suppressed": 0} for i in range(bins)]
    for r in recs:
        i = max(0, min(bins - 1, int(r["b"]) - 1))
        key = "alert" if r["outcome"] == "alert" else ("below_threshold" if r["layer"] == "1_threshold_gate" else "suppressed")
        hist[i][key] += r["n"]
    return {"pipeline": pipeline, "meta": describe(pipeline), "base_threshold": base,
            "effective_threshold": row(thr) if thr else None, "source": source, "bins": hist}


@router.get("/operators")
async def operators(tr: TimeRange = Depends(time_range), tz: str = Depends(display_tz),
                    pipeline: str | None = None, _: CurrentUser = Depends(current_user),
                    pool: asyncpg.Pool = Depends(get_pool)):
    w = _alerts(tr, pipeline)
    per_pipeline = await pool.fetch(f"""
        SELECT pipeline,
               COUNT(*) FILTER (WHERE operator_action='confirmed') AS confirmed,
               COUNT(*) FILTER (WHERE operator_action='dismissed') AS dismissed,
               COUNT(*) FILTER (WHERE operator_action IS NULL) AS pending,
               AVG(EXTRACT(EPOCH FROM action_at - timestamp)) FILTER (WHERE action_at IS NOT NULL) AS mtta_s
        FROM alert_log {w.sql()} GROUP BY 1 ORDER BY 1""", *w.args)
    n = len(w.args)
    flow = await pool.fetch(f"""
        SELECT time_bucket(${n+1}, timestamp, ${n+2}) AS t, COUNT(*) AS created,
               COUNT(*) FILTER (WHERE action_at IS NOT NULL) AS reviewed
        FROM alert_log {w.sql()} GROUP BY 1 ORDER BY 1""", *w.args, tr.bucket(), tz)
    backlog, pending = [], 0
    for r in rows(flow):
        pending += r["created"] - r["reviewed"]
        backlog.append({**r, "open": pending})
    people = await pool.fetch("""
        SELECT a.username,
               COUNT(*) FILTER (WHERE a.action='alert.confirm') AS confirmed,
               COUNT(*) FILTER (WHERE a.action='alert.dismiss') AS dismissed,
               AVG(EXTRACT(EPOCH FROM a.at - l.timestamp)) AS avg_response_s
        FROM dashboard.audit_log a JOIN alert_log l ON l.alert_id = a.target
        WHERE a.action IN ('alert.confirm','alert.dismiss') AND a.at >= $1 AND a.at <= $2
        GROUP BY 1 ORDER BY 2 DESC""", tr.start, tr.until)
    out = []
    for r in rows(per_pipeline):
        reviewed = r["confirmed"] + r["dismissed"]
        out.append({**r, "meta": describe(r["pipeline"]),
                    "precision": round(r["confirmed"] / reviewed, 4) if reviewed else None})
    return {"per_pipeline": out, "backlog": backlog, "operators": rows(people), "bucket": tr.bucket_label()}


@router.get("/suppression")
async def suppression(tr: TimeRange = Depends(time_range), pipeline: str | None = None,
                      _: CurrentUser = Depends(current_user), pool: asyncpg.Pool = Depends(get_pool)):
    w = _alerts(tr, pipeline)
    m = len(w.args)
    similarity = await pool.fetch(
        f"SELECT LEAST(width_bucket(COALESCE(suppression_score,0), 0, 1, 10), 10) AS b, COUNT(*) AS n "
        f"FROM alert_log {w.sql()} GROUP BY 1 ORDER BY 1", *w.args)
    rules = await pool.fetch(
        "SELECT source, COUNT(*) FILTER (WHERE expires_at IS NULL OR expires_at > NOW()) AS active, "
        "COUNT(*) AS total FROM suppression_rules GROUP BY 1")
    by_layer, cameras = [], []
    if await has_event_log(pool):
        we = _events(tr, pipeline).add("drop_layer = ANY(?)", ["4a_exact_rules", "4b_semantic"])
        by_layer = await pool.fetch(
            f"SELECT pipeline, drop_layer AS layer, COUNT(*) AS n FROM event_log {we.sql()} GROUP BY 1,2", *we.args)
        cameras = await pool.fetch(
            f"SELECT camera_id, COUNT(*) AS n FROM event_log {we.sql()} GROUP BY 1 ORDER BY 2 DESC LIMIT 10",
            *we.args)
    near_miss = await pool.fetchval(
        f"SELECT COUNT(*) FROM alert_log {w.sql()} AND suppression_score >= ${m+1}", *w.args, 0.8)
    return {
        "similarity_bins": [{"from": round((int(r["b"]) - 1) / 10, 1), "to": round(int(r["b"]) / 10, 1), "n": r["n"]}
                            for r in similarity],
        "near_miss_alerts": near_miss,
        "rules": rows(rules), "by_layer": rows(by_layer), "top_cameras": rows(cameras),
    }


# ── what-if simulator ─────────────────────────────────────────────────────────

class WhatIfIn(BaseModel):
    thresholds: dict[str, float] = Field(default_factory=dict, description="pipeline -> base_threshold")
    zone_multipliers: dict[str, float] = Field(default_factory=dict)
    time_multipliers: list[dict] | None = None


def time_multiplier(hour: int, windows: list[dict]) -> float:
    for w in windows:
        if int(w["hour_start"]) <= hour <= int(w["hour_end"]):
            return float(w["multiplier"])
    return 1.0


def simulate(events: list[dict], base: dict[str, float], zones: dict[str, float],
             windows: list[dict], proposed: WhatIfIn) -> dict[str, dict]:
    """Layer-1 replay: how many past events pass the gate now vs with `proposed`."""
    new_base = {**base, **proposed.thresholds}
    new_zones = {**zones, **proposed.zone_multipliers}
    new_windows = proposed.time_multipliers if proposed.time_multipliers is not None else windows
    out: dict[str, dict] = defaultdict(lambda: {"events": 0, "pass_now": 0, "pass_proposed": 0, "alerts_now": 0})
    for e in events:
        p = e["pipeline"]
        if p not in new_base:
            continue
        hour = int(e["hour_of_day"] or 0)
        thr_now = base[p] * time_multiplier(hour, windows) * zones.get(e["zone_id"], 1.0)
        thr_new = new_base[p] * time_multiplier(hour, new_windows) * new_zones.get(e["zone_id"], 1.0)
        s = out[p]
        s["events"] += 1
        s["pass_now"] += e["raw_confidence"] >= thr_now
        s["pass_proposed"] += e["raw_confidence"] >= thr_new
        s["alerts_now"] += e["outcome"] == "alert"
    for s in out.values():
        s["delta"] = s["pass_proposed"] - s["pass_now"]
        s["estimated_alerts"] = max(0, s["alerts_now"] + s["delta"])
    return dict(out)


@router.post("/whatif")
async def whatif(body: WhatIfIn, tr: TimeRange = Depends(time_range),
                 _: CurrentUser = Depends(current_user), pool: asyncpg.Pool = Depends(get_pool)):
    for k, v in {**body.thresholds, **body.zone_multipliers}.items():
        if not 0 < v <= 2:
            raise HTTPException(422, f"{k}: value must be in (0, 2]")
    if not await has_event_log(pool):
        return {"available": False, "pipelines": {}}
    base = {r["pipeline"]: r["base_threshold"] for r in await pool.fetch("SELECT pipeline, base_threshold FROM threshold_config")}
    zones = {r["zone_id"]: r["risk_multiplier"] for r in await pool.fetch("SELECT zone_id, risk_multiplier FROM zone_config")}
    windows = rows(await pool.fetch("SELECT hour_start, hour_end, multiplier FROM time_multiplier_config ORDER BY id DESC"))
    events = rows(await pool.fetch(
        "SELECT pipeline, zone_id, hour_of_day, raw_confidence, outcome FROM event_log "
        "WHERE received_at >= $1 AND received_at <= $2 LIMIT 200000", tr.start, tr.until))
    result = simulate(events, base, zones, windows, body)
    return {"available": True, "events_considered": len(events),
            "pipelines": {p: {**v, "meta": describe(p)} for p, v in result.items()},
            "note": "Replays the sensitivity gate (layer 1) only; de-dup and suppression may drop some of these."}
