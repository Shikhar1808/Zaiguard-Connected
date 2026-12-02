"""
Runtime schema: config tables can't hold duplicate tiers (tracker A1).
Needs Postgres; skipped when it is unreachable.
"""

import pytest
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError

from config.database import db_session_scope, engine
from db.runtime_schema import ensure_runtime_schema

PIPE = "test_pipe_a1"


async def _db_or_skip():
    try:
        await ensure_runtime_schema(engine)
    except Exception as exc:          # pragma: no cover - environment dependent
        pytest.skip(f"Postgres unavailable: {exc}")


@pytest.mark.asyncio
async def test_duplicate_tier_rows_are_rejected_and_config_is_clean():
    await _db_or_skip()
    try:
        async with db_session_scope() as s:
            await s.execute(text("INSERT INTO tier_config (pipeline, min_confidence, tier) "
                                 "VALUES (:p, 0.5, 'HIGH')"), {"p": PIPE})
        with pytest.raises(IntegrityError):
            async with db_session_scope() as s:
                await s.execute(text("INSERT INTO tier_config (pipeline, min_confidence, tier) "
                                     "VALUES (:p, 0.5, 'LOW')"), {"p": PIPE})
        async with db_session_scope() as s:
            dup_tiers = (await s.execute(text(
                "SELECT count(*) FROM (SELECT 1 FROM tier_config GROUP BY pipeline, min_confidence "
                "HAVING count(*) > 1) d"))).scalar()
            overlaps = (await s.execute(text(
                "SELECT count(*) FROM time_multiplier_config a JOIN time_multiplier_config b "
                "ON a.id < b.id AND a.hour_start <= b.hour_end AND b.hour_start <= a.hour_end"))).scalar()
        assert dup_tiers == 0 and overlaps == 0
    finally:
        async with db_session_scope() as s:
            await s.execute(text("DELETE FROM tier_config WHERE pipeline = :p"), {"p": PIPE})
