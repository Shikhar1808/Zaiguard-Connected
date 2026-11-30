"""
Tests for the event audit trail (event_log), the alert notify trigger and
the dismiss path recording operator_action. Needs the live Postgres, Redis
and Qdrant containers (same as test_pipeline.py).
"""

from __future__ import annotations

import asyncio
import json
import uuid
from datetime import datetime, timezone

import asyncpg
import pytest
import pytest_asyncio
from qdrant_client import AsyncQdrantClient
from redis.asyncio import Redis
from sqlalchemy import text

from config.database import db_session_scope, engine
from config.settings import settings
from config.thresholds import config_loader
from db.runtime_schema import NOTIFY_CHANNEL, ensure_runtime_schema
from feedback.handler import process_feedback
from layers.suppression.semantic import ensure_qdrant_collections
from models.schemas import OperatorAction, OperatorFeedback, Pipeline, RawDetectionEvent
from pipeline import process_event


@pytest_asyncio.fixture(scope="module", autouse=True)
async def setup():
    await ensure_runtime_schema(engine)
    await config_loader.ensure_fresh()


@pytest_asyncio.fixture
async def clients():
    r = Redis(host=settings.redis_host, port=settings.redis_port, db=settings.redis_db,
              decode_responses=True)
    q = AsyncQdrantClient(host=settings.qdrant_host, port=settings.qdrant_port)
    await ensure_qdrant_collections(q)
    yield r, q
    keys = await r.keys("CAM_AUDIT_*")
    if keys:
        await r.delete(*keys)
    await r.aclose()
    await q.close()


def event(cam: str, conf: float) -> RawDetectionEvent:
    return RawDetectionEvent(pipeline=Pipeline.VIOLENCE, raw_confidence=conf, camera_id=cam,
                             zone_id="default", timestamp=datetime.now(timezone.utc))


async def rows_for(cam: str) -> list:
    async with db_session_scope() as s:
        res = await s.execute(text(
            "SELECT outcome, drop_layer, alert_id, effective_threshold FROM event_log "
            "WHERE camera_id = :c ORDER BY received_at"), {"c": cam})
        return res.fetchall()


async def cleanup(cam: str) -> None:
    async with db_session_scope() as s:
        for tbl in ("event_log", "alert_log", "suppression_rules"):
            await s.execute(text(f"DELETE FROM {tbl} WHERE camera_id = :c"), {"c": cam})
        # A dismiss queues a Qdrant embedding in the outbox; drop it so other
        # tests' outbox workers never learn this "dismissed violence" pattern.
        await s.execute(text("DELETE FROM outbox WHERE payload->>'camera_id' = :c"), {"c": cam})


@pytest.mark.asyncio
async def test_every_outcome_is_audited(clients):
    r, q = clients
    cam = f"CAM_AUDIT_{uuid.uuid4().hex[:6]}"
    try:
        async with db_session_scope() as s:
            assert await process_event(event(cam, 0.10), r, s, q) is None      # L1 drop
            a = await process_event(event(cam, 0.97), r, s, q)                 # alert
            assert await process_event(event(cam, 0.97), r, s, q) is None      # L3 dedup
        rows = await rows_for(cam)
        assert [(o, l) for o, l, _, _ in rows] == [
            ("dropped", "1_threshold_gate"), ("alert", None), ("dropped", "3_dedup")]
        assert rows[1][2] == a.alert_id
        assert all(t is not None and 0 < t < 1.5 for *_, t in rows)
    finally:
        await cleanup(cam)


@pytest.mark.asyncio
async def test_dismiss_records_operator_action(clients):
    r, q = clients
    cam = f"CAM_AUDIT_{uuid.uuid4().hex[:6]}"
    try:
        async with db_session_scope() as s:
            a = await process_event(event(cam, 0.97), r, s, q)
        async with db_session_scope() as s:
            await process_feedback(OperatorFeedback(alert_id=a.alert_id, action=OperatorAction.DISMISS),
                                   a, s, r)
        async with db_session_scope() as s:
            row = (await s.execute(text(
                "SELECT operator_action, action_at FROM alert_log WHERE alert_id = :i"),
                {"i": a.alert_id})).fetchone()
        assert row[0] == "dismissed" and row[1] is not None
    finally:
        await cleanup(cam)


@pytest.mark.asyncio
async def test_alert_insert_sends_postgres_notification(clients):
    r, q = clients
    cam = f"CAM_AUDIT_{uuid.uuid4().hex[:6]}"
    got: asyncio.Queue = asyncio.Queue()
    conn = await asyncpg.connect(
        host=settings.postgres_host, port=settings.postgres_port, user=settings.postgres_user,
        password=settings.postgres_password, database=settings.postgres_db)
    await conn.add_listener(NOTIFY_CHANNEL, lambda *args: got.put_nowait(args[-1]))
    try:
        async with db_session_scope() as s:
            a = await process_event(event(cam, 0.97), r, s, q)
        payload = json.loads(await asyncio.wait_for(got.get(), timeout=5))
        assert payload["op"] == "INSERT" and payload["alert_id"] == a.alert_id
        assert payload["camera_id"] == cam and payload["tier"] == "CRITICAL"
    finally:
        await conn.close()
        await cleanup(cam)
