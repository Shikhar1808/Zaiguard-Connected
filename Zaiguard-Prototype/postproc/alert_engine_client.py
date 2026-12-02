"""
postproc/alert_engine_client.py

HTTP client that sends ConfirmedAlerts to the ZaiGuard Alert Engine.

Maps the Prototype's ConfirmedAlert schema to the Alert Engine's
RawDetectionEvent schema and POSTs to /events.

Delivery
--------
One background sender thread drains an in-memory queue, so the Alerter
never blocks on network I/O. If the engine is unreachable, times out,
returns 5xx or rejects the API key, the payload is appended to a spool
file (outputs/alerts/unsent.jsonl) and resent after the next successful
send — alerts are not lost while the engine restarts. Other 4xx answers
mean the payload itself is bad, so retrying can't help; those are logged
and dropped.

The Alert Engine generates its own 384-d sentence embeddings for
semantic suppression — we only send metadata fields.
"""

from __future__ import annotations

import json
import queue
import threading
from datetime import datetime, timezone
from pathlib import Path

import requests

from classifiers.registry import engine_pipeline_for
from core.logger import log
from core.packets import ConfirmedAlert

class AlertEngineClient:
    def __init__(
        self,
        base_url: str = "http://localhost:8000",
        timeout: int = 5,
        api_key: str = "",
        spool_path: str | Path | None = None,
    ) -> None:
        self._url = f"{base_url.rstrip('/')}/events"
        self._timeout = timeout
        self._headers = {"X-API-Key": api_key} if api_key else {}
        self._spool = Path(spool_path) if spool_path else None
        self._q: queue.Queue = queue.Queue(maxsize=1000)
        self._worker: threading.Thread | None = None
        if not api_key:
            log.warning("AlertEngineClient: no ALERT_ENGINE_API_KEY set — the engine will answer 401 "
                        "and alerts will pile up in the spool (set it in .env)")
        log.info("AlertEngineClient initialized | url={} timeout={}s auth={} spool={}",
                 self._url, timeout, bool(api_key), self._spool)

    def _map_to_raw_event(self, alert: ConfirmedAlert) -> dict:
        """
        Maps a ConfirmedAlert to the Alert Engine's RawDetectionEvent JSON.

        pipeline_features feed the engine's semantic-suppression description,
        so only fields that stay stable across repeats of the same situation
        go in. Per-event values (wall-clock seconds, bbox, pixel area) would
        make every description unique and nothing would ever match.
        """
        ts = datetime.fromtimestamp(alert.timestamp, tz=timezone.utc).isoformat()

        pipeline_features = {
            "severity": alert.meta.severity,
            "schedule_summary": alert.meta.schedule_summary,
            "person_count": alert.meta.scene.person_count,
            "track_count": alert.meta.scene.track_count,
            "frame_shape": [alert.meta.frame_height, alert.meta.frame_width],
        }
        if alert.extra.get("crash_type"):
            pipeline_features["crash_type"] = alert.extra["crash_type"]

        return {
            # Prototype event type -> engine pipeline (e.g. road_accident -> accident)
            "pipeline": engine_pipeline_for(alert.event_type),
            "raw_confidence": alert.confidence,
            "camera_id": alert.camera_id,
            "zone_id": alert.zone_id or alert.camera_id,
            "zone_label": alert.meta.camera_label,
            "timestamp": ts,
            # Deterministic evidence path (clips/<day>/<prototype alert_id>/snapshot.jpg,
            # relative to outputs/) — lets the dashboard link engine alerts to
            # their snapshot, clip and full prototype record.
            "frame_ref": alert.snapshot_path,
            "involved_ids": alert.extra.get("involved_ids", [alert.track_id] if alert.track_id >= 0 else []),
            "pipeline_features": pipeline_features,
        }

    # ── delivery ──────────────────────────────────────────────────────────────

    def _post(self, payload: dict) -> str:
        """POST one payload. Returns "ok", "retry" (spool it) or "drop"."""
        try:
            resp = requests.post(self._url, json=payload, headers=self._headers, timeout=self._timeout)
        except requests.ConnectionError:
            log.warning("Alert Engine unreachable at {} — spooled", self._url)
            return "retry"
        except requests.Timeout:
            log.warning("Alert Engine timeout ({}s) — spooled", self._timeout)
            return "retry"
        except Exception as exc:
            log.warning("Alert Engine send failed: {} — spooled", exc)
            return "retry"

        if resp.status_code == 200:
            data = resp.json()
            if data.get("alert"):
                log.info("Alert Engine accepted | id={} tier={}",
                         data["alert"].get("alert_id", "?")[:8], data["alert"].get("tier", "?"))
            else:
                log.debug("Alert Engine filtered | cam={} type={}",
                          payload["camera_id"], payload["pipeline"])
            return "ok"
        if resp.status_code == 401 or resp.status_code >= 500:
            log.warning("Alert Engine HTTP {} | cam={} — spooled (check API key if 401)",
                        resp.status_code, payload["camera_id"])
            return "retry"
        log.error("Alert Engine rejected payload HTTP {} | cam={} body={}",
                  resp.status_code, payload["camera_id"], resp.text[:200])
        return "drop"

    def _spool_append(self, payload: dict) -> None:
        if self._spool is None:
            return
        try:
            self._spool.parent.mkdir(parents=True, exist_ok=True)
            with open(self._spool, "a", encoding="utf-8") as f:
                f.write(json.dumps(payload) + "\n")
        except Exception as exc:
            log.error("Could not spool unsent alert: {}", exc)

    def _flush_spool(self) -> None:
        """Resend spooled payloads; keep the ones that still fail."""
        if self._spool is None or not self._spool.exists():
            return
        lines = [ln for ln in self._spool.read_text(encoding="utf-8").splitlines() if ln.strip()]
        keep = []
        for i, line in enumerate(lines):
            result = self._post(json.loads(line))
            if result == "retry":
                keep = lines[i:]       # engine went away again — stop, keep the rest in order
                break
        if keep:
            self._spool.write_text("\n".join(keep) + "\n", encoding="utf-8")
        else:
            self._spool.unlink(missing_ok=True)
            if lines:
                log.info("Resent {} spooled alert(s)", len(lines))

    def _deliver(self, payload: dict) -> None:
        result = self._post(payload)
        if result == "retry":
            self._spool_append(payload)
        elif result == "ok":
            self._flush_spool()

    def _send_sync(self, alert: ConfirmedAlert) -> None:
        """Blocking send of one alert (used by the worker and tests)."""
        self._deliver(self._map_to_raw_event(alert))

    def _run(self) -> None:
        self._flush_spool()                      # leftovers from a previous run
        while True:
            payload = self._q.get()
            try:
                self._deliver(payload)
            except Exception as exc:             # never let the sender thread die
                log.exception("Alert Engine sender error: {}", exc)
                self._spool_append(payload)

    def send(self, alert: ConfirmedAlert) -> None:
        """Non-blocking: queue the alert for the background sender."""
        if self._worker is None:
            self._worker = threading.Thread(target=self._run, daemon=True, name="alert-engine-send")
            self._worker.start()
        payload = self._map_to_raw_event(alert)
        try:
            self._q.put_nowait(payload)
        except queue.Full:
            self._spool_append(payload)
