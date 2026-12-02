"""
ZaiGuard Alert Engine — idempotent schema additions applied at startup
=====================================================================
db/init/*.sql only runs when the Postgres volume is created. Objects added
after the first release live here too, so existing databases get them on the
next engine start. Every statement is safe to run repeatedly.

  event_log        one row per received event: outcome + which layer dropped
                   it and why. Powers the dashboard's pipeline funnel,
                   drop-reason analytics and threshold what-if simulator.
  alert notify     pg_notify('zaiguard_alerts', …) on alert_log insert/update,
                   so the dashboard pushes alerts and operator decisions live.
"""

from __future__ import annotations

import logging

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

logger = logging.getLogger(__name__)

NOTIFY_CHANNEL = "zaiguard_alerts"

STATEMENTS: list[str] = [
    # Older databases ran two seed files (02_seed_data.sql + seed.sql), leaving
    # duplicate tier rows and overlapping time windows (tracker A1). Keep the
    # first tier row per (pipeline, min_confidence) and the newest time window,
    # then make duplicates impossible.
    """
    DELETE FROM tier_config a USING tier_config b
    WHERE a.pipeline = b.pipeline AND a.min_confidence = b.min_confidence AND a.id > b.id
    """,
    "CREATE UNIQUE INDEX IF NOT EXISTS uq_tier_config ON tier_config (pipeline, min_confidence)",
    """
    DELETE FROM time_multiplier_config a USING time_multiplier_config b
    WHERE b.id > a.id AND a.hour_start <= b.hour_end AND b.hour_start <= a.hour_end
    """,
    # alert_log.description — semantic-suppression text, kept for /feedback dismissals
    "ALTER TABLE alert_log ADD COLUMN IF NOT EXISTS description TEXT",
    """
    CREATE TABLE IF NOT EXISTS event_log (
        received_at         TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        event_time          TIMESTAMPTZ NOT NULL,
        pipeline            TEXT        NOT NULL,
        camera_id           TEXT        NOT NULL,
        zone_id             TEXT        NOT NULL,
        raw_confidence      FLOAT       NOT NULL,
        effective_threshold FLOAT,
        hour_of_day         INT,
        outcome             TEXT        NOT NULL,   -- 'alert' | 'dropped'
        drop_layer          TEXT,                   -- '1_threshold_gate' | '3_dedup' | '4a_exact_rules' | '4b_semantic'
        drop_reason         TEXT,
        alert_id            TEXT,
        is_escalation       BOOLEAN     NOT NULL DEFAULT FALSE,
        suppression_score   FLOAT
    )
    """,
    "SELECT create_hypertable('event_log', 'received_at', "
    "chunk_time_interval => INTERVAL '1 week', if_not_exists => TRUE)",
    "CREATE INDEX IF NOT EXISTS idx_event_log_pipeline ON event_log (pipeline, received_at DESC)",
    f"""
    CREATE OR REPLACE FUNCTION zaiguard_notify_alert() RETURNS trigger AS $$
    BEGIN
        PERFORM pg_notify('{NOTIFY_CHANNEL}', json_build_object(
            'op', TG_OP,
            'alert_id', NEW.alert_id,
            'pipeline', NEW.pipeline,
            'tier', NEW.tier,
            'camera_id', NEW.camera_id,
            'operator_action', NEW.operator_action
        )::text);
        RETURN NEW;
    END;
    $$ LANGUAGE plpgsql
    """,
    "DROP TRIGGER IF EXISTS trg_alert_log_notify ON alert_log",
    "CREATE TRIGGER trg_alert_log_notify AFTER INSERT OR UPDATE ON alert_log "
    "FOR EACH ROW EXECUTE FUNCTION zaiguard_notify_alert()",
]


async def ensure_runtime_schema(engine: AsyncEngine) -> None:
    async with engine.begin() as conn:
        for stmt in STATEMENTS:
            await conn.execute(text(stmt))
    logger.info("Runtime schema verified (event_log, alert notify trigger).")
