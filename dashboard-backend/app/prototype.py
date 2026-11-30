"""
Read-only access to the Zaiguard-Prototype's files:

  config/cameras.yaml, schedules.yaml, thresholds.yaml   camera list + schedules
  outputs/status/cameras.json + frames/<cam>.jpg          live status / thumbnails
  outputs/alerts/<day>/<alert_id>.json                    full prototype record
  outputs/clips/<day>/<alert_id>/snapshot.jpg + clip.*    evidence

Engine alerts point at their evidence through `evidence_frame_ref`
("clips/<day>/<prototype alert id>/snapshot.jpg"), which is how the
dashboard joins the two systems.
"""

from __future__ import annotations

import json
import os
import re
import time
from datetime import datetime
from pathlib import Path

import yaml

from app.settings import Settings

_ENV = re.compile(r"\$\{([A-Za-z0-9_]+)(?::([^}]*))?\}")
_FRAME_REF = re.compile(r"clips/(\d{4}-\d{2}-\d{2})/([0-9a-fA-F-]{8,})/snapshot\.jpg$")
_SAFE_CAM = re.compile(r"^[A-Za-z0-9_.-]{1,80}$")
CLIP_NAMES = ("clip.webm", "clip.mp4")


def _load_yaml(path: Path) -> dict:
    if not path.exists():
        return {}
    text = _ENV.sub(lambda m: os.environ.get(m.group(1), m.group(2) or ""), path.read_text(encoding="utf-8"))
    return yaml.safe_load(text) or {}


def safe_join(base: Path, *parts: str) -> Path | None:
    """Join and resolve; None if the result escapes base (path traversal)."""
    base = base.resolve()
    p = base.joinpath(*parts).resolve()
    return p if p == base or base in p.parents else None


class Prototype:
    def __init__(self, s: Settings) -> None:
        self.s = s

    # ── configuration ─────────────────────────────────────────────────────────

    def cameras(self) -> list[dict]:
        cams = _load_yaml(self.s.prototype_config / "cameras.yaml").get("cameras", []) or []
        schedules = {x.get("camera_id"): x for x in
                     (_load_yaml(self.s.prototype_config / "schedules.yaml").get("schedules", []) or [])}
        out = []
        for c in cams:
            cid = str(c.get("camera_id"))
            sched = schedules.get(cid)
            windows = [{"start": int(w.get("start", 0)), "end": int(w.get("end", 0)),
                        "label": w.get("label", "")} for w in (sched or {}).get("allowed", []) or []]
            out.append({
                "camera_id": cid,
                "label": c.get("label") or cid,
                "enabled": bool(c.get("enabled", True)),
                "source_kind": _source_kind(str(c.get("source", ""))),
                "fps_cap": c.get("fps_cap"),
                "resolution": [c.get("width"), c.get("height")],
                "restricted": bool(sched.get("restricted", True)) if sched else False,
                "allowed_windows": windows,
            })
        return out

    def classifier_flags(self) -> dict[str, bool]:
        ext = _load_yaml(self.s.prototype_config / "thresholds.yaml").get("extensions", {}) or {}
        flags = ext.get("classifiers", {}) or {}
        defaults = {"unauth_access": True, "dog_attack": True, "violence": False, "road_accident": False}
        return {k: bool((flags.get(k) or {}).get("enabled", v)) for k, v in
                {**defaults, **{k: False for k in flags}}.items()}

    # ── live status ───────────────────────────────────────────────────────────

    def status(self) -> dict:
        path = self.s.prototype_outputs / "status" / "cameras.json"
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {"running": False, "age_s": None, "cameras": {}}
        age = time.time() - float(data.get("generated_at", 0))
        return {"running": age <= self.s.status_stale_after_s, "age_s": round(age, 1),
                "cameras": {c["camera_id"]: c for c in data.get("cameras", [])}}

    def frame_path(self, camera_id: str) -> Path | None:
        if not _SAFE_CAM.match(camera_id):
            return None
        p = safe_join(self.s.prototype_outputs, "status", "frames", f"{camera_id}.jpg")
        return p if p and p.is_file() else None

    # ── alert evidence / records ──────────────────────────────────────────────

    @staticmethod
    def parse_frame_ref(frame_ref: str | None) -> tuple[str, str] | None:
        """(day, prototype_alert_id) from an engine evidence_frame_ref."""
        if not frame_ref:
            return None
        m = _FRAME_REF.search(frame_ref.replace("\\", "/"))
        return (m.group(1), m.group(2)) if m else None

    def evidence(self, frame_ref: str | None) -> dict:
        ref = self.parse_frame_ref(frame_ref)
        if not ref:
            return {"prototype_alert_id": None, "snapshot": None, "clip": None, "clip_type": None}
        day, pid = ref
        folder = safe_join(self.s.prototype_outputs, "clips", day, pid)
        snap = folder / "snapshot.jpg" if folder else None
        clip = next((folder / n for n in CLIP_NAMES if folder and (folder / n).is_file()), None)
        return {
            "prototype_alert_id": pid,
            "snapshot": snap if snap and snap.is_file() else None,
            "clip": clip,
            "clip_type": ("video/webm" if clip.suffix == ".webm" else "video/mp4") if clip else None,
        }

    def record(self, frame_ref: str | None) -> dict | None:
        ref = self.parse_frame_ref(frame_ref)
        if not ref:
            return None
        day, pid = ref
        p = safe_join(self.s.prototype_outputs, "alerts", day, f"{pid}.json")
        try:
            return json.loads(p.read_text(encoding="utf-8")) if p else None
        except (OSError, ValueError):
            return None

    def fl_model(self) -> dict:
        p = self.s.fl_model_path
        if not p.exists():
            return {"present": False, "updated_at": None}
        return {"present": True,
                "updated_at": datetime.fromtimestamp(p.stat().st_mtime).astimezone().isoformat(),
                "size_bytes": p.stat().st_size}


def _source_kind(src: str) -> str:
    s = src.lower()
    if s.startswith("rtsp"):
        return "rtsp"
    if s.startswith("http"):
        return "http"
    if s.startswith("device:") or s.isdigit():
        return "webcam"
    return "file"
