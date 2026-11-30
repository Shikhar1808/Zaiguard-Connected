"""
Postgres access (asyncpg pool) + the dashboard's own schema.

The dashboard reads the alert engine's tables (alert_log, event_log,
suppression_rules, *_config) and owns a separate `dashboard` schema for
users and its audit log, so it never collides with engine tables.
"""

from __future__ import annotations

import json
import logging
from datetime import date, datetime
from decimal import Decimal
from typing import Any

import asyncpg
from fastapi import Request

from app.settings import Settings

logger = logging.getLogger(__name__)

DASHBOARD_SCHEMA = [
    "CREATE SCHEMA IF NOT EXISTS dashboard",
    """
    CREATE TABLE IF NOT EXISTS dashboard.users (
        id             SERIAL PRIMARY KEY,
        username       TEXT UNIQUE NOT NULL,
        display_name   TEXT NOT NULL DEFAULT '',
        password_hash  TEXT NOT NULL,
        role           TEXT NOT NULL CHECK (role IN ('admin', 'operator')),
        active         BOOLEAN NOT NULL DEFAULT TRUE,
        created_at     TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        last_login_at  TIMESTAMPTZ
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS dashboard.audit_log (
        id        BIGSERIAL PRIMARY KEY,
        at        TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        username  TEXT NOT NULL,
        action    TEXT NOT NULL,
        target    TEXT,
        details   JSONB NOT NULL DEFAULT '{}'::jsonb
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_dash_audit_at ON dashboard.audit_log (at DESC)",
]


async def _init_conn(conn: asyncpg.Connection) -> None:
    await conn.set_type_codec("jsonb", encoder=json.dumps, decoder=json.loads, schema="pg_catalog")
    await conn.set_type_codec("json", encoder=json.dumps, decoder=json.loads, schema="pg_catalog")


async def create_pool(s: Settings) -> asyncpg.Pool:
    return await asyncpg.create_pool(
        host=s.postgres_host, port=s.postgres_port, user=s.postgres_user,
        password=s.postgres_password, database=s.postgres_db,
        min_size=1, max_size=10, init=_init_conn,
    )


async def ensure_schema(pool: asyncpg.Pool) -> None:
    async with pool.acquire() as conn:
        for stmt in DASHBOARD_SCHEMA:
            await conn.execute(stmt)


def get_pool(request: Request) -> asyncpg.Pool:
    return request.app.state.pool


def jsonable(value: Any) -> Any:
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, dict):
        return {k: jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    return value


def row(r: asyncpg.Record | None) -> dict | None:
    return jsonable(dict(r)) if r is not None else None


def rows(rs: list[asyncpg.Record]) -> list[dict]:
    return [jsonable(dict(r)) for r in rs]


async def audit(pool: asyncpg.Pool, username: str, action: str, target: str | None = None,
                details: dict | None = None) -> None:
    try:
        await pool.execute(
            "INSERT INTO dashboard.audit_log (username, action, target, details) VALUES ($1,$2,$3,$4)",
            username, action, target, details or {},
        )
    except Exception as exc:  # audit must never break the request
        logger.warning("audit write failed: %s", exc)
