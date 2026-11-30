"""
ZaiGuard Dashboard Backend — application factory.

Run:  uvicorn app.main:app --port 8100      (from dashboard-backend/)
Docs: http://localhost:8100/docs
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app import __version__
from app.db import create_pool, ensure_schema
from app.engine_client import EngineClient
from app.prototype import Prototype
from app.realtime import Hub, alert_listener, status_poller
from app.realtime import router as ws_router
from app.routers import alerts, analytics, auth, config, overview
from app.settings import get_settings

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


@asynccontextmanager
async def lifespan(app: FastAPI):
    s = get_settings()
    app.state.pool = await create_pool(s)
    await ensure_schema(app.state.pool)
    await auth.seed_admin(app.state.pool, s)
    app.state.engine = EngineClient(s)
    app.state.prototype = Prototype(s)
    app.state.hub = Hub()
    app.state.listener_ok = False
    tasks = [asyncio.create_task(alert_listener(app)), asyncio.create_task(status_poller(app))]
    yield
    for t in tasks:
        t.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await t
    await app.state.engine.close()
    await app.state.pool.close()


def create_app() -> FastAPI:
    s = get_settings()
    app = FastAPI(title="ZaiGuard Dashboard API", version=__version__, lifespan=lifespan)
    app.add_middleware(CORSMiddleware, allow_origins=s.cors_list, allow_credentials=True,
                       allow_methods=["*"], allow_headers=["*"])
    for r in (auth.router, overview.router, alerts.router, analytics.router, config.router):
        app.include_router(r, prefix="/api")
    app.include_router(ws_router)

    @app.get("/api/health")
    async def health():
        return {"status": "ok", "version": __version__}

    @app.exception_handler(Exception)
    async def unhandled(request: Request, exc: Exception):  # pragma: no cover - safety net
        logging.getLogger("app").exception("Unhandled error on %s", request.url.path)
        return JSONResponse({"detail": "Internal server error"}, status_code=500)

    return app


app = create_app()
