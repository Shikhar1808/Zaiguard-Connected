"""Alerts: list / filter / detail / operator feedback / CSV export, and evidence media."""

from __future__ import annotations

import csv
import io
from typing import Literal

import asyncpg
from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import FileResponse, Response, StreamingResponse
from pydantic import BaseModel

from app.db import audit, get_pool, jsonable, row, rows
from app.engine_client import EngineError
from app.filters import ALERT_COLUMNS, TimeRange, alert_where, time_range
from app.registry import describe
from app.security import CurrentUser, current_user

router = APIRouter(tags=["alerts"])

SORTS = {"newest": "timestamp DESC", "oldest": "timestamp ASC",
         "confidence": "effective_conf DESC", "tier": "array_position(ARRAY['CRITICAL','HIGH','MEDIUM','LOW'], tier), timestamp DESC"}


class FeedbackIn(BaseModel):
    action: Literal["confirm", "dismiss"]
    permanent: bool = False


def decorate(request: Request, a: dict) -> dict:
    ev = request.app.state.prototype.evidence(a.get("evidence_frame_ref"))
    base = f"/api/media/alerts/{a['alert_id']}"
    a["status"] = a.get("operator_action") or "pending"
    a["pipeline_meta"] = describe(a["pipeline"])
    a["media"] = {
        "snapshot_url": f"{base}/snapshot" if ev["snapshot"] else None,
        "clip_url": f"{base}/clip" if ev["clip"] else None,
        "clip_type": ev["clip_type"],
        "prototype_alert_id": ev["prototype_alert_id"],
    }
    return a


@router.get("/alerts")
async def list_alerts(
    request: Request,
    tr: TimeRange = Depends(time_range),
    pipeline: str | None = None, tier: str | None = None, camera: str | None = None,
    status: str | None = None, q: str | None = None,
    sort: str = "newest", page: int = Query(1, ge=1), size: int = Query(25, ge=1, le=200),
    _: CurrentUser = Depends(current_user), pool: asyncpg.Pool = Depends(get_pool),
):
    if sort not in SORTS:
        raise HTTPException(422, f"sort must be one of {sorted(SORTS)}")
    w = alert_where(tr, pipeline, tier, camera, status, q)
    total = await pool.fetchval(f"SELECT COUNT(*) FROM alert_log {w.sql()}", *w.args)
    n = len(w.args)
    recs = await pool.fetch(
        f"SELECT {ALERT_COLUMNS} FROM alert_log {w.sql()} ORDER BY {SORTS[sort]} "
        f"LIMIT ${n + 1} OFFSET ${n + 2}", *w.args, size, (page - 1) * size)
    return {"items": [decorate(request, a) for a in rows(recs)], "total": total,
            "page": page, "size": size, "pages": max(1, -(-total // size))}


@router.get("/alerts/export.csv")
async def export_csv(
    tr: TimeRange = Depends(time_range),
    pipeline: str | None = None, tier: str | None = None, camera: str | None = None,
    status: str | None = None, q: str | None = None,
    user: CurrentUser = Depends(current_user), pool: asyncpg.Pool = Depends(get_pool),
):
    w = alert_where(tr, pipeline, tier, camera, status, q)
    recs = await pool.fetch(f"SELECT {ALERT_COLUMNS} FROM alert_log {w.sql()} ORDER BY timestamp DESC LIMIT 50000",
                            *w.args)
    buf = io.StringIO()
    cols = ["alert_id", "timestamp", "pipeline", "tier", "camera_id", "zone_id", "zone_label",
            "raw_confidence", "effective_conf", "suppression_score", "operator_action", "action_at"]
    writer = csv.DictWriter(buf, fieldnames=cols, extrasaction="ignore")
    writer.writeheader()
    for r in rows(recs):
        writer.writerow(r)
    await audit(pool, user.username, "alerts.export", None, {"count": len(recs)})
    return StreamingResponse(iter([buf.getvalue()]), media_type="text/csv",
                             headers={"Content-Disposition": 'attachment; filename="zaiguard-alerts.csv"'})


async def _fetch(pool: asyncpg.Pool, alert_id: str) -> dict:
    rec = await pool.fetchrow(f"SELECT {ALERT_COLUMNS} FROM alert_log WHERE alert_id=$1", alert_id)
    if rec is None:
        raise HTTPException(404, "Alert not found")
    return row(rec)


@router.get("/alerts/{alert_id}")
async def alert_detail(alert_id: str, request: Request, _: CurrentUser = Depends(current_user),
                       pool: asyncpg.Pool = Depends(get_pool)):
    a = decorate(request, await _fetch(pool, alert_id))
    audit_row = await pool.fetchrow(
        "SELECT effective_threshold, is_escalation, received_at FROM event_log WHERE alert_id=$1 "
        "AND outcome='alert' ORDER BY received_at DESC LIMIT 1", alert_id) if await _has_event_log(pool) else None
    a["engine"] = row(audit_row) or {}
    a["prototype"] = request.app.state.prototype.record(a.get("evidence_frame_ref"))
    related = await pool.fetch(
        f"SELECT {ALERT_COLUMNS} FROM alert_log WHERE camera_id=$1 AND pipeline=$2 AND alert_id<>$3 "
        "ORDER BY timestamp DESC LIMIT 6", a["camera_id"], a["pipeline"], alert_id)
    a["related"] = [decorate(request, r) for r in rows(related)]
    a["review"] = rows(await pool.fetch(
        "SELECT at, username, action, details FROM dashboard.audit_log WHERE target=$1 ORDER BY at", alert_id))
    return a


async def _has_event_log(pool: asyncpg.Pool) -> bool:
    return bool(await pool.fetchval("SELECT to_regclass('public.event_log') IS NOT NULL"))


@router.post("/alerts/{alert_id}/feedback")
async def feedback(alert_id: str, body: FeedbackIn, request: Request,
                   user: CurrentUser = Depends(current_user), pool: asyncpg.Pool = Depends(get_pool)):
    await _fetch(pool, alert_id)
    if body.permanent and body.action != "dismiss":
        raise HTTPException(422, "'permanent' only applies to dismiss")
    try:
        result = await request.app.state.engine.feedback(alert_id, body.action, body.permanent)
    except EngineError as exc:
        if exc.status in (401, 403):   # engine key problem, not the operator's session — don't log them out
            raise HTTPException(502, "Alert engine rejected the API key — check ENGINE_API_KEY") from exc
        raise HTTPException(502 if exc.status >= 500 else exc.status, exc.detail) from exc
    await audit(pool, user.username, f"alert.{body.action}", alert_id, {"permanent": body.permanent})
    return {"result": jsonable(result), "alert": decorate(request, await _fetch(pool, alert_id))}


# ── media ─────────────────────────────────────────────────────────────────────

NO_STORE = {"Cache-Control": "no-store"}


@router.get("/media/alerts/{alert_id}/{kind}")
async def alert_media(alert_id: str, kind: Literal["snapshot", "clip"], request: Request,
                      _: CurrentUser = Depends(current_user), pool: asyncpg.Pool = Depends(get_pool)):
    a = await _fetch(pool, alert_id)
    ev = request.app.state.prototype.evidence(a.get("evidence_frame_ref"))
    path = ev["snapshot"] if kind == "snapshot" else ev["clip"]
    if path is None:
        raise HTTPException(404, f"No {kind} for this alert")
    media_type = "image/jpeg" if kind == "snapshot" else ev["clip_type"]
    return FileResponse(path, media_type=media_type, headers={"Cache-Control": "private, max-age=3600"})


@router.get("/media/cameras/{camera_id}/frame.jpg")
async def camera_frame(camera_id: str, request: Request, _: CurrentUser = Depends(current_user)):
    path = request.app.state.prototype.frame_path(camera_id)
    if path is None:
        return Response(status_code=404, headers=NO_STORE)
    return FileResponse(path, media_type="image/jpeg", headers=NO_STORE)
