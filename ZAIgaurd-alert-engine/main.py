"""
ZaiGuard Alert Engine — FastAPI Application
=============================================
The HTTP interface to the Alert Engine. This is what teammates'
modules actually call.

ENDPOINTS
---------
POST /events     — upstream classifiers POST a RawDetectionEvent here.
                    Returns the DashboardAlert if one was emitted, or
                    a 204-style {"alert": null} if the event was dropped.

POST /feedback    — dashboard POSTs OperatorFeedback here when an
                    operator dismisses or confirms an alert.
                    (Full implementation in Step 10 — stub for now.)

GET  /health      — pings Postgres, Redis, Qdrant. Used by ops/monitoring
                    to confirm all dependencies are reachable.

GET  /config      — returns current threshold/tier/zone config as JSON.
                    Lets the dashboard display current settings.

PUT  /config/reload — forces an immediate config cache refresh, bypassing
                    the TTL. Called after the dashboard updates a value
                    in Postgres directly, so the change takes effect
                    without waiting up to 60 seconds.

STARTUP / SHUTDOWN
------------------
FastAPI's lifespan context manager replaces the older @app.on_event
startup/shutdown decorators. On startup: load config, ensure Qdrant
collections exist. On shutdown: close all connections cleanly.
"""

from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager

import secrets

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import HTMLResponse, PlainTextResponse
from qdrant_client import AsyncQdrantClient
from redis.asyncio import Redis
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from config.database import (
    async_session_factory,
    close_all_connections,
    engine as db_engine,
    get_db_session,
    get_qdrant_client,
    get_redis_client,
    health_check,
)
from config.settings import settings
from config.thresholds import config_loader
from db.runtime_schema import ensure_runtime_schema
from feedback.handler import process_feedback, process_outbox_batch
from layers.suppression.semantic import embedder, ensure_qdrant_collections
from models.schemas import OperatorFeedback, RawDetectionEvent
from pipeline import process_event

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────
# Background outbox worker task
# ─────────────────────────────────────────────────────────────

async def _outbox_worker_loop() -> None:
    """
    Runs continuously while the app is alive, draining the outbox
    table every 5 seconds. Each iteration opens its own DB session
    so failures in one batch don't affect the next.
    """
    logger.info("Outbox worker started.")
    while True:
        try:
            async with async_session_factory() as session:
                processed = await process_outbox_batch(
                    session=session,
                    qdrant_client=get_qdrant_client(),
                )
                if processed:
                    logger.info(
                        "outbox.worker.drained", extra={"processed": processed}
                    )
        except Exception as e:
            logger.error("outbox.worker.error: %s", e, exc_info=True)

        await asyncio.sleep(5)


# ─────────────────────────────────────────────────────────────
# Lifespan — startup and shutdown
# ─────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Alert Engine starting up...")

    await ensure_runtime_schema(db_engine)

    await config_loader.ensure_fresh()
    logger.info("Threshold config loaded.")

    qdrant = get_qdrant_client()
    await ensure_qdrant_collections(qdrant)
    logger.info("Qdrant collections verified.")

    # Load the sentence model now, not inside the first /events request.
    # Failure is not fatal: Layer 4B fails open (never hides alerts) and retries on use.
    try:
        await asyncio.to_thread(embedder.ensure_loaded)
    except Exception as e:
        logger.error("embedding_model.load_failed — semantic suppression disabled until it loads: %s", e)

    if not settings.api_key:
        logger.warning("API_KEY is empty — /events, /feedback and /config/reload accept anyone")

    # Start outbox worker as a background asyncio task
    outbox_task = asyncio.create_task(_outbox_worker_loop())
    logger.info("Outbox worker task started.")
    logger.info("Alert Engine ready.")

    yield   # app runs here

    outbox_task.cancel()
    try:
        await outbox_task
    except asyncio.CancelledError:
        pass

    logger.info("Alert Engine shutting down...")
    await close_all_connections()
    logger.info("All connections closed.")


app = FastAPI(
    title="ZaiGuard Alert Engine",
    description="Alert generation, thresholding, and suppression pipeline",
    version="0.1.0",
    lifespan=lifespan,
)


# ─────────────────────────────────────────────────────────────
# Dependency providers
# ─────────────────────────────────────────────────────────────

def require_api_key(x_api_key: str = Header(default="")) -> None:
    """Rejects writes without the shared X-API-Key (no-op when API_KEY is unset)."""
    if settings.api_key and not secrets.compare_digest(x_api_key, settings.api_key):
        raise HTTPException(status_code=401, detail="invalid or missing X-API-Key")


def get_redis() -> Redis:
    return get_redis_client()


def get_qdrant() -> AsyncQdrantClient:
    return get_qdrant_client()


# ─────────────────────────────────────────────────────────────
# POST /events
# ─────────────────────────────────────────────────────────────

@app.post("/events", response_model=dict, dependencies=[Depends(require_api_key)])
async def receive_event(
    event: RawDetectionEvent,
    session: AsyncSession = Depends(get_db_session),
    redis_client: Redis = Depends(get_redis),
    qdrant_client: AsyncQdrantClient = Depends(get_qdrant),
):
    """
    Receives a raw detection event and runs it through the full
    five-layer pipeline.

    Returns {"alert": DashboardAlert} if the event survived all
    layers, or {"alert": null} if dropped at any gate. A null
    response is NOT an error — upstream classifiers should not retry.
    """
    alert = await process_event(event, redis_client, session, qdrant_client)
    return {"alert": alert.model_dump() if alert is not None else None}


# ─────────────────────────────────────────────────────────────
# POST /feedback
# ─────────────────────────────────────────────────────────────

@app.post("/feedback", dependencies=[Depends(require_api_key)])
async def receive_feedback(
    feedback: OperatorFeedback,
    session: AsyncSession = Depends(get_db_session),
    redis_client: Redis = Depends(get_redis),
):
    """
    Processes operator feedback from the dashboard.

    DISMISS: writes a suppression_rules row + outbox row (for Qdrant
    embedding) in a single Postgres transaction. The outbox worker
    running in the background will pick up the embedding write within
    ~5 seconds.

    CONFIRM: marks the alert confirmed in alert_log and clears the
    Redis dedup key so the incident keeps producing fresh alerts.

    The dashboard must include the full alert details in the request
    body so the handler can build the suppression rule without an
    extra DB roundtrip.
    """
    # Retrieve the alert from alert_log — needed to build the rule
    result = await session.execute(
        text("""
            SELECT alert_id, pipeline, camera_id, zone_id, zone_label,
                   raw_confidence, effective_conf, timestamp,
                   evidence_frame_ref, involved_ids, suppression_score, tier,
                   description
            FROM alert_log
            WHERE alert_id = :alert_id
        """),
        {"alert_id": feedback.alert_id},
    )
    row = result.fetchone()

    if row is None:
        raise HTTPException(
            status_code=404,
            detail=f"Alert {feedback.alert_id} not found in alert_log",
        )

    # Reconstruct a minimal DashboardAlert from the row
    from datetime import datetime, timezone
    from models.schemas import AlertTier, DashboardAlert, Pipeline

    alert = DashboardAlert(
        alert_id=row[0],
        pipeline=Pipeline(row[1]),
        camera_id=row[2],
        zone_id=row[3],
        zone_label=row[4],
        raw_confidence=row[5],
        effective_conf=row[6],
        timestamp=row[7] if row[7].tzinfo else row[7].replace(tzinfo=timezone.utc),
        evidence_frame_ref=row[8],
        involved_ids=row[9] or [],
        suppression_score=row[10] or 0.0,
        tier=AlertTier(row[11]),
    )

    result = await process_feedback(
        feedback=feedback,
        alert=alert,
        session=session,
        redis_client=redis_client,
        description=row[12],
    )
    return result


# ─────────────────────────────────────────────────────────────
# GET /health
# ─────────────────────────────────────────────────────────────

@app.get("/health")
async def health():
    """
    Pings Postgres, Redis, Qdrant.
    Returns 200 if all healthy, 503 if any dependency is unreachable.
    """
    status = await health_check()
    if not all(status.values()):
        raise HTTPException(status_code=503, detail=status)
    return {"status": "healthy", "services": status}


# ─────────────────────────────────────────────────────────────
# GET /alerts
# ─────────────────────────────────────────────────────────────

@app.get("/alerts")
async def get_recent_alerts(
    request: Request,
    limit: int = 20,
    format: str = "auto",
    session: AsyncSession = Depends(get_db_session),
):
    """
    Returns the most recent alerts generated and stored in alert_log.
    Supports ?format=html, ?format=text, or ?format=json (and auto-detects browser visits).
    """
    result = await session.execute(
        text("""
            SELECT alert_id, pipeline, tier, camera_id, zone_id, zone_label,
                   raw_confidence, effective_conf, timestamp, evidence_frame_ref,
                   involved_ids, suppression_score
            FROM alert_log
            ORDER BY timestamp DESC
            LIMIT :limit
        """),
        {"limit": limit},
    )
    rows = result.fetchall()
    alerts = []
    for r in rows:
        mapping = dict(r._mapping)
        if mapping.get("timestamp") and not mapping["timestamp"].tzinfo:
            from datetime import timezone
            mapping["timestamp"] = mapping["timestamp"].replace(tzinfo=timezone.utc)
        alerts.append(mapping)

    accept = request.headers.get("accept", "")
    use_html = format == "html" or (format == "auto" and "text/html" in accept)
    use_text = format == "text"

    if use_text:
        lines = [
            f"==========================================================================================",
            f"                                RECENTLY GENERATED ALERTS ({len(alerts)})                           ",
            f"==========================================================================================",
        ]
        for i, a in enumerate(alerts, 1):
            lines.append(f"\n[{i}] Alert ID: {a['alert_id']}")
            lines.append(f"    Pipeline      : {a['pipeline']}")
            lines.append(f"    Tier          : {a['tier']}")
            lines.append(f"    Camera        : {a['camera_id']}")
            lines.append(f"    Zone Label    : {a['zone_label']}")
            lines.append(f"    Confidence    : raw={a['raw_confidence']:.2f} | effective={a['effective_conf']:.2f}")
            lines.append(f"    Timestamp     : {a['timestamp']}")
            lines.append(f"    Suppr. Score  : {a['suppression_score']:.2f}")
        lines.append(f"\n==========================================================================================")
        return PlainTextResponse("\n".join(lines))

    if use_html:
        rows_html = ""
        tier_colors = {
            "CRITICAL": "background: rgba(255, 68, 68, 0.2); color: #ff4444; border: 1px solid #ff4444;",
            "HIGH": "background: rgba(255, 153, 0, 0.2); color: #ff9900; border: 1px solid #ff9900;",
            "MEDIUM": "background: rgba(255, 221, 0, 0.2); color: #ffdd00; border: 1px solid #ffdd00;",
            "LOW": "background: rgba(0, 204, 102, 0.2); color: #00cc66; border: 1px solid #00cc66;"
        }
        for a in alerts:
            t_style = tier_colors.get(a["tier"], "background: #333; color: #fff;")
            ts_str = str(a["timestamp"]).split(".")[0] + " UTC" if a.get("timestamp") else "N/A"
            rows_html += f"""
            <tr>
                <td style="padding: 12px; border-bottom: 1px solid #2a2a2a; font-family: monospace;">{ts_str}</td>
                <td style="padding: 12px; border-bottom: 1px solid #2a2a2a; font-weight: 600; color: #61dafb;">{a['pipeline']}</td>
                <td style="padding: 12px; border-bottom: 1px solid #2a2a2a;"><span style="padding: 4px 8px; border-radius: 4px; font-weight: bold; font-size: 12px; {t_style}">{a['tier']}</span></td>
                <td style="padding: 12px; border-bottom: 1px solid #2a2a2a;">{a['camera_id']} <span style="color: #888;">({a['zone_label']})</span></td>
                <td style="padding: 12px; border-bottom: 1px solid #2a2a2a; font-family: monospace;">{a['raw_confidence']:.2f} / {a['effective_conf']:.2f}</td>
                <td style="padding: 12px; border-bottom: 1px solid #2a2a2a; font-family: monospace; color: #aaa;">{a['alert_id']}</td>
            </tr>
            """
        html_content = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <title>ZaiGuard Live Alert Feed</title>
            <meta http-equiv="refresh" content="5">
            <style>
                body {{ background: #121212; color: #e0e0e0; font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; margin: 40px; }}
                .container {{ max-width: 1200px; margin: 0 auto; background: #1e1e1e; padding: 24px; border-radius: 12px; box-shadow: 0 8px 32px rgba(0,0,0,0.5); border: 1px solid #2d2d2d; }}
                h1 {{ margin-top: 0; color: #ffffff; display: flex; justify-content: space-between; align-items: center; font-size: 24px; }}
                .badge {{ font-size: 14px; background: #2d2d2d; padding: 6px 12px; border-radius: 20px; color: #aaa; font-weight: normal; }}
                table {{ width: 100%; border-collapse: collapse; margin-top: 20px; text-align: left; }}
                th {{ padding: 12px; border-bottom: 2px solid #3d3d3d; color: #aaa; font-size: 13px; text-transform: uppercase; letter-spacing: 1px; }}
            </style>
        </head>
        <body>
            <div class="container">
                <h1>ZaiGuard Live Alert Engine Feed <span class="badge">Auto-refreshing every 5s | Total: {len(alerts)}</span></h1>
                <table>
                    <thead>
                        <tr>
                            <th>Timestamp</th>
                            <th>Pipeline</th>
                            <th>Tier</th>
                            <th>Camera & Zone</th>
                            <th>Confidence</th>
                            <th>Alert ID</th>
                        </tr>
                    </thead>
                    <tbody>
                        {rows_html if alerts else '<tr><td colspan="6" style="padding: 24px; text-align: center; color: #777;">No alerts recorded yet. Trigger a detection from Zaiguard-Prototype!</td></tr>'}
                    </tbody>
                </table>
            </div>
        </body>
        </html>
        """
        return HTMLResponse(content=html_content)

    return {"count": len(alerts), "alerts": alerts}


# ─────────────────────────────────────────────────────────────
# GET /config
# ─────────────────────────────────────────────────────────────

@app.get("/config")
async def get_config():
    """Returns the currently cached threshold/tier/zone config."""
    await config_loader.ensure_fresh()
    cache = config_loader._cache
    return {
        "thresholds": {
            pipeline: {
                "base_threshold":   values[0],
                "dedup_ttl_seconds": values[1],
                "escalation_delta": values[2],
            }
            for pipeline, values in cache.thresholds.items()
        },
        "time_multipliers": [
            {"hour_start": h0, "hour_end": h1, "multiplier": m}
            for h0, h1, m in cache.time_multipliers
        ],
        "zone_multipliers":      cache.zone_multipliers,
        "tier_rules":            cache.tier_rules,
        "similarity_thresholds": cache.similarity_thresholds,
    }


# ─────────────────────────────────────────────────────────────
# PUT /config/reload
# ─────────────────────────────────────────────────────────────

@app.put("/config/reload", dependencies=[Depends(require_api_key)])
async def reload_config():
    """Forces an immediate config reload from Postgres."""
    await config_loader.force_reload()
    return {"status": "reloaded"}


# ─────────────────────────────────────────────────────────────
# Root
# ─────────────────────────────────────────────────────────────

@app.get("/")
async def root():
    return {"service": "ZaiGuard Alert Engine", "version": "0.1.0", "docs": "/docs"}

