"""
Real-time push to every open dashboard over one WebSocket (/ws/events).

  alert.created / alert.updated   from Postgres LISTEN 'zaiguard_alerts'
                                  (trigger added by the engine, see
                                  ZAIgaurd-alert-engine/db/runtime_schema.py)
  cameras.status                  prototype status file, when it changes
  health                          engine/prototype health every 10 s
"""

from __future__ import annotations

import asyncio
import json
import logging

import asyncpg
from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from app.db import jsonable
from app.filters import ALERT_COLUMNS
from app.security import websocket_user
from app.settings import get_settings

logger = logging.getLogger(__name__)
CHANNEL = "zaiguard_alerts"
router = APIRouter()


class Hub:
    def __init__(self) -> None:
        self.clients: set[WebSocket] = set()
        self.last_cameras: str = ""

    async def broadcast(self, message: dict) -> None:
        if not self.clients:
            return
        data = json.dumps(jsonable(message))
        dead = []
        for ws in list(self.clients):
            try:
                await ws.send_text(data)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.clients.discard(ws)


async def alert_listener(app) -> None:
    """LISTEN for alert_log changes; reconnects forever."""
    s, hub, pool = get_settings(), app.state.hub, app.state.pool
    queue: asyncio.Queue = asyncio.Queue()
    while True:
        conn = None
        try:
            conn = await asyncpg.connect(host=s.postgres_host, port=s.postgres_port, user=s.postgres_user,
                                         password=s.postgres_password, database=s.postgres_db)
            await conn.add_listener(CHANNEL, lambda *a: queue.put_nowait(a[-1]))
            app.state.listener_ok = True
            while True:
                payload = json.loads(await queue.get())
                rec = await pool.fetchrow(f"SELECT {ALERT_COLUMNS} FROM alert_log WHERE alert_id=$1",
                                          payload["alert_id"])
                if rec:
                    kind = "alert.created" if payload.get("op") == "INSERT" else "alert.updated"
                    await hub.broadcast({"type": kind, "alert": dict(rec)})
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            app.state.listener_ok = False
            logger.warning("alert listener error (%s) — retrying in 3s", exc)
            await asyncio.sleep(3)
        finally:
            if conn is not None:
                try:
                    await conn.close()
                except Exception:
                    pass


async def status_poller(app) -> None:
    hub, proto, engine = app.state.hub, app.state.prototype, app.state.engine
    tick = 0
    while True:
        try:
            st = proto.status()
            snapshot = json.dumps(st["cameras"], sort_keys=True, default=str)
            if snapshot != hub.last_cameras:
                hub.last_cameras = snapshot
                await hub.broadcast({"type": "cameras.status", "running": st["running"],
                                     "cameras": list(st["cameras"].values())})
            if tick % 5 == 0:
                h = await engine.health()
                await hub.broadcast({"type": "health", "engine": h, "prototype_running": st["running"]})
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.debug("status poller: %s", exc)
        tick += 1
        await asyncio.sleep(2)


@router.websocket("/ws/events")
async def events(ws: WebSocket) -> None:
    user = websocket_user(ws, get_settings())
    if user is None:
        await ws.close(code=4401)
        return
    await ws.accept()
    hub: Hub = ws.app.state.hub
    hub.clients.add(ws)
    await ws.send_text(json.dumps({"type": "hello", "user": user.username}))
    try:
        while True:
            msg = await ws.receive_text()        # client pings keep the socket alive
            if msg == "ping":
                await ws.send_text(json.dumps({"type": "pong"}))
    except WebSocketDisconnect:
        pass
    finally:
        hub.clients.discard(ws)
