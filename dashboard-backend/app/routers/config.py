"""
Engine configuration (read: everyone, write: admin) and suppression rules.

Writes go straight to the engine's config tables inside one transaction,
are recorded in dashboard.audit_log, and then the engine is told to reload
(PUT /config/reload) so the change applies to the very next event.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Literal

import asyncpg
from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field, model_validator

from app.db import audit, get_pool, row, rows
from app.engine_client import EngineError
from app.registry import HIDDEN, describe
from app.security import CurrentUser, current_user, require_admin

router = APIRouter(tags=["settings"])
TIERS = ("CRITICAL", "HIGH", "MEDIUM", "LOW")


class ThresholdIn(BaseModel):
    pipeline: str = Field(pattern=r"^[a-z][a-z0-9_]{1,40}$")
    base_threshold: float = Field(gt=0, le=1)
    dedup_ttl_seconds: int = Field(ge=5, le=86400)
    escalation_delta: float = Field(gt=0, le=1)


class TierRule(BaseModel):
    min_confidence: float = Field(ge=0, le=1)
    tier: Literal["CRITICAL", "HIGH", "MEDIUM", "LOW"]


class TiersIn(BaseModel):
    pipeline: str = Field(pattern=r"^[a-z][a-z0-9_]{1,40}$")
    rules: list[TierRule] = Field(min_length=1, max_length=8)

    @model_validator(mode="after")
    def distinct_thresholds(self) -> "TiersIn":
        mins = [r.min_confidence for r in self.rules]
        if len(set(mins)) != len(mins):
            raise ValueError("each tier rule needs a different min_confidence")
        return self


class ZoneIn(BaseModel):
    zone_id: str = Field(pattern=r"^[A-Za-z0-9_.-]{1,64}$")
    zone_label: str = Field(min_length=1, max_length=80)
    risk_multiplier: float = Field(gt=0, le=2)


class TimeWindowIn(BaseModel):
    hour_start: int = Field(ge=0, le=23)
    hour_end: int = Field(ge=0, le=23)
    multiplier: float = Field(gt=0, le=2)
    label: str = Field(default="", max_length=40)

    @model_validator(mode="after")
    def ordered(self) -> "TimeWindowIn":
        if self.hour_start > self.hour_end:
            raise ValueError("hour_start must be <= hour_end (split overnight windows in two)")
        return self


class SimilarityIn(BaseModel):
    pipeline: str = Field(pattern=r"^[a-z][a-z0-9_]{1,40}$")
    similarity_threshold: float = Field(ge=0.5, le=1)


class RuleIn(BaseModel):
    camera_id: str = Field(min_length=1, max_length=80)
    pipeline: str = Field(pattern=r"^[a-z][a-z0-9_]{1,40}$")
    zone_id: str | None = Field(default=None, max_length=64)
    hour_start: int | None = Field(default=None, ge=0, le=23)
    hour_end: int | None = Field(default=None, ge=0, le=23)
    days_mask: int | None = Field(default=None, ge=1, le=127)
    expires_in_hours: float | None = Field(default=24, gt=0, le=24 * 365)

    @model_validator(mode="after")
    def hours_pair(self) -> "RuleIn":
        if (self.hour_start is None) != (self.hour_end is None):
            raise ValueError("set both hour_start and hour_end, or neither")
        if self.hour_start is not None and self.hour_start > self.hour_end:
            raise ValueError("hour_start must be <= hour_end")
        return self


async def _reload(request: Request) -> dict:
    try:
        return {"engine_reloaded": True, **(await request.app.state.engine.reload_config())}
    except EngineError as exc:
        return {"engine_reloaded": False, "detail": exc.detail}


@router.get("/settings")
async def get_settings_(_: CurrentUser = Depends(current_user), pool: asyncpg.Pool = Depends(get_pool)):
    thresholds = rows(await pool.fetch("SELECT * FROM threshold_config ORDER BY pipeline"))
    tiers = rows(await pool.fetch("SELECT pipeline, min_confidence, tier FROM tier_config "
                                  "ORDER BY pipeline, min_confidence DESC"))
    by_pipe: dict[str, list] = {}
    for t in tiers:
        by_pipe.setdefault(t["pipeline"], []).append({"min_confidence": t["min_confidence"], "tier": t["tier"]})
    sim = {r["pipeline"]: r["similarity_threshold"] for r in await pool.fetch(
        "SELECT pipeline, similarity_threshold FROM suppression_similarity_config")}
    return {
        "pipelines": [{**t, "meta": describe(t["pipeline"]), "tiers": by_pipe.get(t["pipeline"], []),
                       "similarity_threshold": sim.get(t["pipeline"])}
                      for t in thresholds if t["pipeline"] not in HIDDEN],
        "zones": rows(await pool.fetch("SELECT * FROM zone_config ORDER BY zone_id")),
        "time_multipliers": rows(await pool.fetch(
            "SELECT hour_start, hour_end, multiplier, label FROM time_multiplier_config ORDER BY hour_start")),
        "changes": rows(await pool.fetch(
            "SELECT at, username, action, target, details FROM dashboard.audit_log "
            "WHERE action LIKE 'settings.%' OR action LIKE 'rule.%' ORDER BY at DESC LIMIT 25")),
    }


@router.put("/settings/thresholds")
async def put_thresholds(body: list[ThresholdIn], request: Request,
                         admin: CurrentUser = Depends(require_admin), pool: asyncpg.Pool = Depends(get_pool)):
    async with pool.acquire() as conn, conn.transaction():
        for t in body:
            await conn.execute(
                "INSERT INTO threshold_config (pipeline, base_threshold, dedup_ttl_seconds, escalation_delta) "
                "VALUES ($1,$2,$3,$4) ON CONFLICT (pipeline) DO UPDATE SET base_threshold=EXCLUDED.base_threshold, "
                "dedup_ttl_seconds=EXCLUDED.dedup_ttl_seconds, escalation_delta=EXCLUDED.escalation_delta",
                t.pipeline, t.base_threshold, t.dedup_ttl_seconds, t.escalation_delta)
            if t.pipeline == "unauth_access":     # engine alias keeps the legacy name in sync
                await conn.execute(
                    "UPDATE threshold_config SET base_threshold=$1, dedup_ttl_seconds=$2, escalation_delta=$3 "
                    "WHERE pipeline='trespassing'", t.base_threshold, t.dedup_ttl_seconds, t.escalation_delta)
    await audit(pool, admin.username, "settings.thresholds", ",".join(t.pipeline for t in body),
                {"values": [t.model_dump() for t in body]})
    return await _reload(request)


@router.put("/settings/tiers")
async def put_tiers(body: TiersIn, request: Request, admin: CurrentUser = Depends(require_admin),
                    pool: asyncpg.Pool = Depends(get_pool)):
    async with pool.acquire() as conn, conn.transaction():
        await conn.execute("DELETE FROM tier_config WHERE pipeline=$1", body.pipeline)
        for r in body.rules:
            await conn.execute("INSERT INTO tier_config (pipeline, min_confidence, tier) VALUES ($1,$2,$3)",
                               body.pipeline, r.min_confidence, r.tier)
    await audit(pool, admin.username, "settings.tiers", body.pipeline, body.model_dump())
    return await _reload(request)


@router.put("/settings/zones")
async def put_zones(body: list[ZoneIn], request: Request, admin: CurrentUser = Depends(require_admin),
                    pool: asyncpg.Pool = Depends(get_pool)):
    async with pool.acquire() as conn, conn.transaction():
        for z in body:
            await conn.execute(
                "INSERT INTO zone_config (zone_id, zone_label, risk_multiplier) VALUES ($1,$2,$3) "
                "ON CONFLICT (zone_id) DO UPDATE SET zone_label=EXCLUDED.zone_label, "
                "risk_multiplier=EXCLUDED.risk_multiplier", z.zone_id, z.zone_label, z.risk_multiplier)
    await audit(pool, admin.username, "settings.zones", ",".join(z.zone_id for z in body),
                {"values": [z.model_dump() for z in body]})
    return await _reload(request)


@router.delete("/settings/zones/{zone_id}")
async def delete_zone(zone_id: str, request: Request, admin: CurrentUser = Depends(require_admin),
                      pool: asyncpg.Pool = Depends(get_pool)):
    if zone_id == "default":
        raise HTTPException(400, "The default zone cannot be removed")
    if await pool.fetchval("DELETE FROM zone_config WHERE zone_id=$1 RETURNING zone_id", zone_id) is None:
        raise HTTPException(404, "Zone not found")
    await audit(pool, admin.username, "settings.zone_delete", zone_id)
    return await _reload(request)


@router.put("/settings/time-multipliers")
async def put_time(body: list[TimeWindowIn], request: Request, admin: CurrentUser = Depends(require_admin),
                   pool: asyncpg.Pool = Depends(get_pool)):
    covered: set[int] = set()
    for w in body:
        hours = set(range(w.hour_start, w.hour_end + 1))
        if covered & hours:
            raise HTTPException(422, f"Time windows overlap at hour(s) {sorted(covered & hours)}")
        covered |= hours
    async with pool.acquire() as conn, conn.transaction():
        await conn.execute("DELETE FROM time_multiplier_config")
        for w in body:
            await conn.execute("INSERT INTO time_multiplier_config (hour_start, hour_end, multiplier, label) "
                               "VALUES ($1,$2,$3,$4)", w.hour_start, w.hour_end, w.multiplier, w.label)
    await audit(pool, admin.username, "settings.time_multipliers", None,
                {"values": [w.model_dump() for w in body]})
    return await _reload(request)


@router.put("/settings/similarity")
async def put_similarity(body: list[SimilarityIn], request: Request, admin: CurrentUser = Depends(require_admin),
                         pool: asyncpg.Pool = Depends(get_pool)):
    async with pool.acquire() as conn, conn.transaction():
        for s in body:
            await conn.execute(
                "INSERT INTO suppression_similarity_config (pipeline, similarity_threshold) VALUES ($1,$2) "
                "ON CONFLICT (pipeline) DO UPDATE SET similarity_threshold=EXCLUDED.similarity_threshold",
                s.pipeline, s.similarity_threshold)
    await audit(pool, admin.username, "settings.similarity", ",".join(s.pipeline for s in body),
                {"values": [s.model_dump() for s in body]})
    return await _reload(request)


# ── suppression rules ─────────────────────────────────────────────────────────

RULE_COLUMNS = ("id::text AS id, camera_id, zone_id, pipeline, hour_start, hour_end, days_mask, "
                "created_at, expires_at, source, (expires_at IS NULL OR expires_at > NOW()) AS active")


@router.get("/rules")
async def list_rules(include_expired: bool = False, _: CurrentUser = Depends(current_user),
                     pool: asyncpg.Pool = Depends(get_pool)):
    where = "" if include_expired else "WHERE expires_at IS NULL OR expires_at > NOW()"
    out = rows(await pool.fetch(f"SELECT {RULE_COLUMNS} FROM suppression_rules {where} ORDER BY created_at DESC"))
    for r in out:
        r["pipeline_meta"] = describe(r["pipeline"])
    return out


@router.post("/rules", status_code=201)
async def create_rule(body: RuleIn, admin: CurrentUser = Depends(require_admin),
                      pool: asyncpg.Pool = Depends(get_pool)):
    expires = (datetime.now(timezone.utc) + timedelta(hours=body.expires_in_hours)
               if body.expires_in_hours else None)
    rec = await pool.fetchrow(
        f"INSERT INTO suppression_rules (camera_id, zone_id, pipeline, hour_start, hour_end, days_mask, "
        f"expires_at, source) VALUES ($1,$2,$3,$4,$5,$6,$7,'manual') RETURNING {RULE_COLUMNS}",
        body.camera_id, body.zone_id, body.pipeline, body.hour_start, body.hour_end, body.days_mask, expires)
    out = row(rec)
    await audit(pool, admin.username, "rule.create", out["id"], body.model_dump())
    return out


@router.post("/rules/{rule_id}/expire")
async def expire_rule(rule_id: str, admin: CurrentUser = Depends(require_admin),
                      pool: asyncpg.Pool = Depends(get_pool)):
    try:
        rec = await pool.fetchrow(
            f"UPDATE suppression_rules SET expires_at = NOW() WHERE id = $1::uuid RETURNING {RULE_COLUMNS}", rule_id)
    except asyncpg.DataError as exc:
        raise HTTPException(422, "Invalid rule id") from exc
    if rec is None:
        raise HTTPException(404, "Rule not found")
    await audit(pool, admin.username, "rule.expire", rule_id)
    return row(rec)


@router.delete("/rules/{rule_id}", status_code=204)
async def delete_rule(rule_id: str, admin: CurrentUser = Depends(require_admin),
                      pool: asyncpg.Pool = Depends(get_pool)):
    try:
        gone = await pool.fetchval("DELETE FROM suppression_rules WHERE id = $1::uuid RETURNING id", rule_id)
    except asyncpg.DataError as exc:
        raise HTTPException(422, "Invalid rule id") from exc
    if gone is None:
        raise HTTPException(404, "Rule not found")
    await audit(pool, admin.username, "rule.delete", rule_id)
