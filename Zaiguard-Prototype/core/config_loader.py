"""
core/config_loader.py

Pydantic v2 config models.

Design change: no zones/polygons.
The unit of access control is the camera itself.
Each camera has a schedule — a list of allowed time windows.
Any detection outside ALL windows is a violation.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
import os

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


WEEKDAYS = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]

# Every classifier name a camera can list in `detect:` (classifiers/registry.py)
DETECT_NAMES = {"unauth_access", "dog_attack", "violence", "road_accident"}

# ─────────────────────────────────────────────────────────────────────────────
# Time window — one contiguous allowed period
# ─────────────────────────────────────────────────────────────────────────────

class TimeWindow(BaseModel):
    """
    A single allowed access window.

    start / end are integers 0–23 (hour of day, 24-h clock).
    Overnight windows are supported: start=22, end=6 means 22:00–06:00.
    label is optional free text shown in alert meta.

    Examples
    --------
    Office hours only:  start=8,  end=18
    Overnight guard:    start=20, end=6
    Always open:        start=0,  end=23  (or just omit the camera from cameras.yaml)
    """
    start: int = Field(ge=0, le=23)
    end: int   = Field(ge=0, le=23)
    label: str = ""
    # Optional weekdays (mon..sun) the window applies on; None = every day.
    # An overnight window belongs to the day it starts: days=[fri], 22→6
    # covers Friday 22:00 until Saturday 06:00.
    days: list[str] | None = None

    def is_active(self, hour: int, weekday: int | None = None) -> bool:
        """True if *hour* (and *weekday*, 0=Mon, when given) is inside this window."""
        if self.start <= self.end:
            return self.start <= hour <= self.end and self._on_day(weekday)
        # Overnight wrap: e.g. 22 → 6; the early-morning part belongs to the previous day
        if hour >= self.start:
            return self._on_day(weekday)
        if hour <= self.end:
            return self._on_day(None if weekday is None else (weekday - 1) % 7)
        return False

    def _on_day(self, weekday: int | None) -> bool:
        return self.days is None or weekday is None or WEEKDAYS[weekday] in self.days

    @field_validator("days", mode="before")
    @classmethod
    def valid_days(cls, v: Any) -> Any:
        if v is None:
            return None
        days = [str(d).strip().lower()[:3] for d in v]
        bad = [d for d in days if d not in WEEKDAYS]
        if bad:
            raise ValueError(f"unknown day(s) {bad}; use {WEEKDAYS}")
        return days

    @field_validator("start", "end", mode="before")
    @classmethod
    def coerce_int(cls, v: Any) -> int:
        return int(v)


# ─────────────────────────────────────────────────────────────────────────────
# Camera schedule — one entry per camera in cameras.yaml
# ─────────────────────────────────────────────────────────────────────────────

class CameraSchedule(BaseModel):
    """
    Access schedule for one camera.

    camera_id    must match an entry in cameras.yaml.
    allowed      list of TimeWindow. Any detection that does NOT fall inside
                 at least one window is a violation.
    restricted   false → classifier skips this camera entirely.

    If a camera has no schedule entry at all, it defaults to unrestricted
    (pipeline.py creates a pass-through CameraSchedule with restricted=False).
    """
    camera_id: str
    label: str = ""                          # human-readable camera name for alerts
    restricted: bool = True
    allowed: list[TimeWindow] = Field(default_factory=list)

    def is_allowed_now(self, hour: int, weekday: int | None = None) -> bool:
        """
        True  → current hour is inside at least one allowed window.
        False → violation (any detection should be flagged).
        An empty allowed list means "never allowed" (always restricted).
        """
        if not self.restricted:
            return True
        return any(w.is_active(hour, weekday) for w in self.allowed)

    @property
    def schedule_summary(self) -> str:
        """Human-readable summary for log lines."""
        if not self.restricted:
            return "unrestricted"
        if not self.allowed:
            return "always restricted"
        parts = [f"{w.start:02d}:00-{w.end:02d}:00" + (f" {'/'.join(w.days)}" if w.days else "")
                 for w in self.allowed]
        return "allowed " + ", ".join(parts)


# ─────────────────────────────────────────────────────────────────────────────
# Camera hardware config
# ─────────────────────────────────────────────────────────────────────────────

class CameraConfig(BaseModel):
    camera_id: str
    source: str
    label: str = ""
    enabled: bool = True
    fps_cap: int = Field(default=25, ge=1, le=120)
    # Frames per second sent to the AI models; None = thresholds.motion_sample_fps
    sample_fps: int | None = Field(default=None, ge=1, le=60)
    width: int = Field(default=1280, ge=1)
    height: int = Field(default=720, ge=1)
    # Classifiers that run on this camera. None (key missing) = every enabled
    # classifier; [] = preview/recording only.
    detect: list[str] | None = None

    @field_validator("detect")
    @classmethod
    def known_detections(cls, v: list[str] | None) -> list[str] | None:
        bad = sorted(set(v or []) - DETECT_NAMES)
        if bad:
            raise ValueError(f"unknown detect name(s) {bad}; use {sorted(DETECT_NAMES)}")
        return v


# ─────────────────────────────────────────────────────────────────────────────
# Thresholds
# ─────────────────────────────────────────────────────────────────────────────

class ThresholdConfig(BaseModel):
    # Unknown keys are kept, so a new classifier (violence, road_accident, …)
    # can read its own `<event_type>_*` settings from thresholds.yaml without
    # any change to this model. Read them with getattr(cfg, "violence_score", default).
    model_config = ConfigDict(extra="allow")

    # ── backbone ──────────────────────────────────────────────────────────────
    backbone_model: str = "weights/backbone.onnx"
    backbone_input_size: list[int] = Field(default=[640, 640])
    backbone_conf: float = Field(default=0.40, ge=0.0, le=1.0)
    backbone_nms_iou: float = Field(default=0.45, ge=0.0, le=1.0)
    onnx_intra_threads: int = Field(default=4, ge=1)   # CPU threads per ONNX session

    # ── motion gate ───────────────────────────────────────────────────────────
    motion_threshold: float = Field(default=4.0, ge=0.0)
    motion_sample_fps: int = Field(default=5, ge=1, le=60)

    # ── unauth_access ─────────────────────────────────────────────────────────
    # Sliding window: how many recent frames to evaluate
    unauth_min_frames: int = Field(default=7, ge=1)
    # Fraction of window frames that must be violations to fire
    unauth_score: float = Field(default=0.60, ge=0.0, le=1.0)
    # Per-track cooldown: seconds before the same track can re-trigger
    unauth_cooldown_s: float = Field(default=30.0, ge=0.0)
    # Global cooldown: suppress same camera firing again within N seconds
    unauth_global_cooldown_s: float = Field(default=15.0, ge=0.0)
    # Second gate in deduplicator — independent of classifier score
    unauth_min_confidence: float = Field(default=0.50, ge=0.0, le=1.0)

    # ── road_accident (vehicle-track trigger + crash_type_model.onnx) ─────────
    accident_clip_len: int = Field(default=32, ge=1)          # frames per type-model input
    accident_min_iou: float = Field(default=0.05, ge=0.0, le=1.0)  # two vehicle boxes touching
    accident_min_speed: float = Field(default=1.5, ge=0.0)    # box sizes/s before braking counts (~25 km/h car)
    accident_track_len: int = Field(default=16, ge=8)         # samples per vehicle for speed
    accident_score: float = Field(default=0.60, ge=0.0, le=1.0)   # deceleration (0..1) for a hit
    accident_window: int = Field(default=5, ge=1)             # recent frames considered
    accident_min_hits: int = Field(default=3, ge=1)           # hit frames in window needed to fire
    accident_cooldown_s: float = Field(default=60.0, ge=0.0)
    accident_global_cooldown_s: float = Field(default=60.0, ge=0.0)
    accident_min_confidence: float = Field(default=0.60, ge=0.0, le=1.0)
    accident_class_labels: list[str] = Field(
        default=["sideswipe", "rear_end", "single", "head_on", "t_bone"]
    )
    # ── dog_attack / threat detection ─────────────────────────────────────────
    dog_attack_accel_threshold: float = Field(default=15.0, ge=0.0)
    dog_attack_ar_var_threshold: float = Field(default=0.05, ge=0.0)
    dog_attack_min_frames: int = Field(default=5, ge=1)
    dog_attack_score: float = Field(default=0.60, ge=0.0, le=1.0)
    dog_attack_cooldown_s: float = Field(default=30.0, ge=0.0)
    dog_attack_global_cooldown_s: float = Field(default=15.0, ge=0.0)
    dog_attack_min_confidence: float = Field(default=0.50, ge=0.0, le=1.0)

    # ── violence (pose → 10 features × 32 frames → GRU) ───────────────────────
    violence_pose_size: int = Field(default=640, ge=160)          # pose model input px (multiple of 32)
    violence_pose_conf: float = Field(default=0.25, ge=0.0, le=1.0)
    violence_score: float = Field(default=0.50, ge=0.0, le=1.0)   # p(violence) for a positive window
    violence_history: int = Field(default=8, ge=1)                # recent windows considered
    violence_min_consecutive: int = Field(default=4, ge=1)        # positive windows in a row to fire
    violence_cooldown_s: float = Field(default=30.0, ge=0.0)
    violence_global_cooldown_s: float = Field(default=30.0, ge=0.0)
    violence_min_confidence: float = Field(default=0.50, ge=0.0, le=1.0)

    # ── clip / snapshot settings ─────────────────────────────────────────────────
    clip_fps:      int = Field(default=5,  ge=1, le=30)
    clip_pre_s:    int = Field(default=3,  ge=0)
    clip_post_s:   int = Field(default=2,  ge=0)
    clip_format:   str = "mp4"          # "mp4" or "jpeg_seq"
    clip_jpeg_quality: int = Field(default=70, ge=10, le=100)
    snapshot_jpeg_quality: int = Field(default=80, ge=10, le=100)

    @field_validator("backbone_input_size")
    @classmethod
    def input_size_valid(cls, v: list) -> list:
        if len(v) != 2 or not all(isinstance(x, int) and x > 0 for x in v):
            raise ValueError("backbone_input_size must be [W, H] positive ints")
        return v


# ─────────────────────────────────────────────────────────────────────────────
# App-level
# ─────────────────────────────────────────────────────────────────────────────

class AppConfig(BaseModel):
    cameras: list[CameraConfig] = Field(default_factory=list)
    schedules: list[CameraSchedule] = Field(default_factory=list)
    thresholds: ThresholdConfig = Field(default_factory=ThresholdConfig)
    queue_maxsize: int = Field(default=32, ge=1)
    log_level: str = "INFO"
    alert_output_dir: str = "outputs"
    save_clips: bool = True
    retention_days: int = Field(default=30, ge=0)   # 0 = no auto-cleanup

    # ── Part 2 extension points ────────────────────────────────────────────────
    # Each key maps to a dict of sub-config for that module.
    # Part 2 owners enable their module by setting enabled=True.
    extensions: dict[str, Any] = Field(default_factory=lambda: {
        # See classifiers/registry.py — enabled flags for every classifier
        "classifiers": {
            "unauth_access": {"enabled": True},
            "dog_attack":    {"enabled": True},
            "violence":      {"enabled": False},
            "road_accident": {"enabled": False, "model": "models/crash_type_model.onnx"},
        },
    })

    @model_validator(mode="after")
    def at_least_one_enabled_camera(self) -> "AppConfig":
        enabled = [c for c in self.cameras if c.enabled]
        if not enabled:
            raise ValueError(
                "No enabled cameras configured. At least 1 camera is required "
                "in config/cameras.yaml (enabled: true). There is no upper limit "
                "on the number of cameras."
            )
        return self

    @model_validator(mode="after")
    def schedules_reference_valid_cameras(self) -> "AppConfig":
        cam_ids = {c.camera_id for c in self.cameras}
        for s in self.schedules:
            if s.camera_id not in cam_ids and cam_ids:
                raise ValueError(
                    f"Schedule references unknown camera_id '{s.camera_id}'. "
                    f"Known cameras: {sorted(cam_ids)}"
                )
        return self

    def schedule_for(self, camera_id: str) -> CameraSchedule:
        """Return the schedule for a camera, or an unrestricted default."""
        for s in self.schedules:
            if s.camera_id == camera_id:
                return s
        return CameraSchedule(camera_id=camera_id, restricted=False)

    def sample_fps_by_camera(self) -> dict[str, int]:
        """AI frame rate of every camera: `sample_fps` (or the global default), but
        never above `fps_cap`, the fastest rate the reader delivers."""
        return {c.camera_id: min(c.sample_fps or self.thresholds.motion_sample_fps, c.fps_cap)
                for c in self.cameras}

    def detects(self, camera_id: str, event_type: str) -> bool:
        """Should *event_type* run on this camera (cameras.yaml `detect:`)?"""
        cam = next((c for c in self.cameras if c.camera_id == camera_id), None)
        return cam is None or cam.detect is None or event_type in cam.detect

    def unauth_schedules(self) -> list[CameraSchedule]:
        """schedules.yaml, plus 'always restricted' for cameras that list
        unauth_access in `detect:` but have no schedule entry."""
        have = {s.camera_id for s in self.schedules}
        extra = [CameraSchedule(camera_id=c.camera_id, label=c.label, restricted=True, allowed=[])
                 for c in self.cameras
                 if c.detect and "unauth_access" in c.detect and c.camera_id not in have]
        return list(self.schedules) + extra


# ─────────────────────────────────────────────────────────────────────────────
# Loader
# ─────────────────────────────────────────────────────────────────────────────

_PROJECT_ROOT = Path(__file__).resolve().parent.parent   # next to main.py


def _load_env_file(base_dir: Path) -> None:
    """Load the first .env found in the config dir, its parent, or the project
    root (so a --config dir outside the repo still gets the API key)."""
    env_file = next((d / ".env" for d in (base_dir, base_dir.parent, _PROJECT_ROOT)
                     if (d / ".env").exists()), None)
    if env_file is not None:
        with open(env_file) as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    k, v = k.strip(), v.strip().strip("'\"")
                    if k not in os.environ:
                        os.environ[k] = v


def _expand_env_vars(content: str) -> str:
    """Expand ${VAR_NAME} or ${VAR_NAME:default_value} in YAML text."""
    import re
    pattern = re.compile(r"\$\{([A-Za-z0-9_]+)(?::([^}]*))?\}")
    def replace(match):
        var_name = match.group(1)
        default_val = match.group(2) if match.group(2) is not None else ""
        return os.environ.get(var_name) or default_val   # empty VAR= in .env falls back to default
    return pattern.sub(replace, content)


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    _load_env_file(path.parent)
    with open(path, encoding="utf-8") as f:
        content = f.read()
    expanded = _expand_env_vars(content)
    return yaml.safe_load(expanded) or {}


def load_config(config_dir: str | Path = "config") -> AppConfig:
    base = Path(config_dir)

    raw_cameras   = _load_yaml(base / "cameras.yaml")
    raw_schedules = _load_yaml(base / "schedules.yaml")
    raw_thresh    = _load_yaml(base / "thresholds.yaml")

    cameras = [CameraConfig(**c) for c in raw_cameras.get("cameras", [])]

    schedules = []
    for s in raw_schedules.get("schedules", []):
        s = dict(s)
        raw_windows = s.pop("allowed", [])
        windows = [TimeWindow(**w) for w in raw_windows]
        schedules.append(CameraSchedule(allowed=windows, **s))

    thresh_raw = raw_thresh.get("thresholds", {})
    thresholds = ThresholdConfig(**thresh_raw) if thresh_raw else ThresholdConfig()
    app_raw    = raw_thresh.get("app", {})

    # Extensions live at top-level in thresholds.yaml (alongside app/thresholds)
    extensions_raw = raw_thresh.get("extensions", {})

    kwargs = {k: v for k, v in app_raw.items() if k in AppConfig.model_fields}
    if extensions_raw:
        kwargs["extensions"] = extensions_raw

    return AppConfig(
        cameras=cameras,
        schedules=schedules,
        thresholds=thresholds,
        **kwargs,
    )