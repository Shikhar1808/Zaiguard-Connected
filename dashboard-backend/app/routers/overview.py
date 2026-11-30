"""Overview, cameras, pipeline registry and system health."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import asyncpg
from fastapi import APIRouter, Depends, HTTPException, Request

from app import __version__
from app.db import get_pool, row, rows
from app.filters import ALERT_COLUMNS, display_tz
from app.registry import HIDDEN, describe
from app.routers.alerts import decorate
from app.security import CurrentUser, current_user

router = APIRouter(tags=["overview"])

LAYERS = [
    ("received", "Events received", "Raw detections posted by edge nodes"),
    ("1_threshold_gate", "Sensitivity gate", "Confidence below the time/zone-adjusted threshold"),
    ("3_dedup", "Burst de-duplication", "Repeat of an active incident (Redis)"),
    ("4a_exact_rules", "Rule suppression", "Matched an operator suppression rule (Postgres)"),
    ("4b_semantic", "Semantic suppression", "Similar to a dismissed alert (Qdrant)"),
    ("alert", "Alerts raised", "Tiered and delivered to operators"),
]


async def known_pipelines(pool: asyncpg.Pool) -> list[str]:
    names = {r["pipeline"] for r in await pool.fetch(
        "SELECT pipeline FROM threshold_config UNION SELECT DISTINCT pipeline FROM alert_log")}
    return sorted(n for n in names if n not in HIDDEN)


async def layer_counts(pool: asyncpg.Pool, since: datetime) -> dict:
    if not await pool.fetchval("SELECT to_regclass('public.event_log') IS NOT NULL"):
        return {}
    recs = await pool.fetch(
        "SELECT COALESCE(drop_layer, outcome) AS k, COUNT(*) AS n FROM event_log "
        "WHERE received_at >= $1 GROUP BY 1", since)
    counts = {r["k"]: r["n"] for r in recs}
    counts["received"] = sum(counts.values())
    return counts


@router.get("/meta/pipelines")
async def pipelines(request: Request, _: CurrentUser = Depends(current_user),
                    pool: asyncpg.Pool = Depends(get_pool)):
    flags = request.app.state.prototype.classifier_flags()
    out = []
    for p in await known_pipelines(pool):
        meta = describe(p)
        meta["edge_enabled"] = flags.get(meta["prototype_event"])
        out.append(meta)
    return out


@router.get("/overview")
async def overview(request: Request, _: CurrentUser = Depends(current_user),
                   pool: asyncpg.Pool = Depends(get_pool)):
    now = datetime.now(timezone.utc)
    day_ago = now - timedelta(hours=24)
    midnight = now.astimezone().replace(hour=0, minute=0, second=0, microsecond=0)
    k = await pool.fetchrow(
        """
        SELECT
          COUNT(*) FILTER (WHERE timestamp >= $1)                                        AS alerts_today,
          COUNT(*) FILTER (WHERE timestamp >= $2)                                        AS alerts_24h,
          COUNT(*) FILTER (WHERE operator_action IS NULL)                                AS pending,
          COUNT(*) FILTER (WHERE operator_action IS NULL AND tier IN ('CRITICAL','HIGH')) AS open_urgent,
          COUNT(*) FILTER (WHERE operator_action IS NULL AND tier = 'CRITICAL')          AS open_critical,
          COUNT(*) FILTER (WHERE operator_action = 'confirmed' AND action_at >= $2)      AS confirmed_24h,
          COUNT(*) FILTER (WHERE operator_action = 'dismissed' AND action_at >= $2)      AS dismissed_24h
        FROM alert_log
        """, midnight, day_ago)
    series = await pool.fetch(
        "SELECT time_bucket('1 hour', timestamp) AS t, tier, COUNT(*) AS n FROM alert_log "
        "WHERE timestamp >= $1 GROUP BY 1, 2 ORDER BY 1", day_ago)
    recent = await pool.fetch(f"SELECT {ALERT_COLUMNS} FROM alert_log ORDER BY timestamp DESC LIMIT 8")
    by_pipeline = await pool.fetch(
        "SELECT pipeline, COUNT(*) AS n FROM alert_log WHERE timestamp >= $1 GROUP BY 1 ORDER BY 2 DESC", day_ago)

    proto = request.app.state.prototype
    st = proto.status()
    cams = proto.cameras()
    online = sum(1 for c in cams if st["running"] and st["cameras"].get(c["camera_id"], {}).get("status") == "connected")
    layers = await layer_counts(pool, day_ago)
    return {
        "kpis": {**row(k), "cameras_online": online, "cameras_total": sum(c["enabled"] for c in cams),
                 "prototype_running": st["running"]},
        "series": rows(series),
        "recent": [decorate(request, a) for a in rows(recent)],
        "by_pipeline": [{**r, "meta": describe(r["pipeline"])} for r in rows(by_pipeline)],
        "pipeline_layers": [{"id": lid, "label": lbl, "hint": hint, "count": layers.get(lid, 0)}
                            for lid, lbl, hint in LAYERS],
    }


# ── cameras ───────────────────────────────────────────────────────────────────

def _merge_camera(c: dict, st: dict, has_frame: bool = True) -> dict:
    live = st["cameras"].get(c["camera_id"], {}) if st["running"] else {}
    status = live.get("status") or ("disabled" if not c["enabled"] else "offline")
    hour = datetime.now().hour
    allowed = any((w["start"] <= hour <= w["end"]) if w["start"] <= w["end"]
                  else (hour >= w["start"] or hour <= w["end"]) for w in c["allowed_windows"])
    return {**c, "status": status, "live": live,
            "restricted_now": bool(c["restricted"] and not allowed),
            "frame_url": f"/api/media/cameras/{c['camera_id']}/frame.jpg" if live and has_frame else None}


@router.get("/cameras")
async def cameras(request: Request, _: CurrentUser = Depends(current_user),
                  pool: asyncpg.Pool = Depends(get_pool)):
    proto = request.app.state.prototype
    st = proto.status()
    since = datetime.now(timezone.utc) - timedelta(hours=24)
    stats = {r["camera_id"]: dict(r) for r in await pool.fetch(
        "SELECT camera_id, COUNT(*) AS alerts_24h, MAX(timestamp) AS last_alert_at, "
        "COUNT(*) FILTER (WHERE operator_action IS NULL) AS pending "
        "FROM alert_log WHERE timestamp >= $1 GROUP BY 1", since)}
    out = []
    for c in proto.cameras():
        m = _merge_camera(c, st, proto.frame_path(c["camera_id"]) is not None)
        s = stats.get(c["camera_id"], {})
        m.update(alerts_24h=s.get("alerts_24h", 0), pending=s.get("pending", 0),
                 last_alert_at=s["last_alert_at"].isoformat() if s.get("last_alert_at") else None)
        out.append(m)
    return {"prototype_running": st["running"], "status_age_s": st["age_s"], "cameras": out}


@router.get("/cameras/{camera_id}")
async def camera_detail(camera_id: str, request: Request, tz: str = Depends(display_tz),
                        _: CurrentUser = Depends(current_user), pool: asyncpg.Pool = Depends(get_pool)):
    proto = request.app.state.prototype
    cam = next((c for c in proto.cameras() if c["camera_id"] == camera_id), None)
    if cam is None:
        raise HTTPException(404, "Camera not found in prototype config")
    m = _merge_camera(cam, proto.status(), proto.frame_path(camera_id) is not None)
    since = datetime.now(timezone.utc) - timedelta(days=7)
    m["hourly"] = rows(await pool.fetch(
        "SELECT EXTRACT(HOUR FROM timestamp AT TIME ZONE $3)::int AS hour, COUNT(*) AS n "
        "FROM alert_log WHERE camera_id=$1 AND timestamp >= $2 GROUP BY 1 ORDER BY 1", camera_id, since, tz))
    m["by_pipeline"] = rows(await pool.fetch(
        "SELECT pipeline, COUNT(*) AS n FROM alert_log WHERE camera_id=$1 AND timestamp >= $2 GROUP BY 1",
        camera_id, since))
    m["recent"] = [decorate(request, a) for a in rows(await pool.fetch(
        f"SELECT {ALERT_COLUMNS} FROM alert_log WHERE camera_id=$1 ORDER BY timestamp DESC LIMIT 12", camera_id))]
    return m


# ── system ────────────────────────────────────────────────────────────────────

@router.get("/system/health")
async def system_health(request: Request, _: CurrentUser = Depends(current_user),
                        pool: asyncpg.Pool = Depends(get_pool)):
    db_ok = True
    try:
        await pool.fetchval("SELECT 1")
    except Exception:
        db_ok = False
    proto = request.app.state.prototype
    st = proto.status()
    counts = await pool.fetchrow(
        "SELECT (SELECT COUNT(*) FROM alert_log) AS alerts, "
        "(SELECT COUNT(*) FROM suppression_rules WHERE expires_at IS NULL OR expires_at > NOW()) AS active_rules")
    return {
        "backend": {"ok": True, "version": __version__,
                    "live_clients": len(request.app.state.hub.clients),
                    "live_listener": getattr(request.app.state, "listener_ok", False)},
        "database": {"ok": db_ok},
        "engine": await request.app.state.engine.health(),
        "prototype": {"running": st["running"], "status_age_s": st["age_s"], "cameras": len(st["cameras"])},
        "model": proto.fl_model(),
        "totals": row(counts),
    }
