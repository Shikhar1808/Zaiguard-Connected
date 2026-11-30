"""
ingestion/source_resolver.py

Resolves a camera source string to a working cv2.VideoCapture.

Supported sources: device:N, rtsp://, http(s)://, or a video file path.
If the configured source can't be opened, returns (None, None) — never a
different feed. The reader thread retries every few seconds.
"""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Optional

import cv2

from core.logger import log

_OPEN_TIMEOUT_S  = 5


def _try_open(source: str | int, label: str) -> Optional[cv2.VideoCapture]:
    try:
        cap      = cv2.VideoCapture(source)
        deadline = time.monotonic() + _OPEN_TIMEOUT_S
        while time.monotonic() < deadline:
            if cap.isOpened():
                ok, _ = cap.read()
                if ok:
                    log.info("Source opened — {} ({})", label, source)
                    return cap
            time.sleep(0.1)
        cap.release()
    except Exception as exc:
        log.debug("Open attempt failed for {}: {}", label, exc)
    return None


def _is_rtsp(s: str)         -> bool: return s.lower().startswith("rtsp://")
def _is_http(s: str)         -> bool: return bool(re.match(r"https?://", s, re.I))
def _is_device(s: str)       -> bool: return bool(re.match(r"^device:\d+$", s, re.I))
def _is_video_file(s: str)   -> bool:
    p = Path(s)
    return p.exists() and p.suffix.lower() in {
        ".mp4", ".avi", ".mkv", ".mov", ".h264", ".h265", ".ts", ".flv", ".webm",
    }


def resolve_source(
    source: str,
    camera_id: str = "unknown",
) -> tuple[Optional[cv2.VideoCapture], Optional[str]]:
    log.info("[{}] Resolving source: {}", camera_id, source)

    if _is_device(source):
        idx = int(source.split(":")[1])
        cap = _try_open(idx, source)
        if cap:
            return cap, source
        log.warning("[{}] Device {} unavailable", camera_id, source)

    elif _is_rtsp(source):
        cap = _try_open(source, "RTSP")
        if cap:
            return cap, source
        log.warning("[{}] RTSP unreachable: {}", camera_id, source)

    elif _is_video_file(source):
        cap = _try_open(source, "file")
        if cap:
            return cap, source
        log.warning("[{}] Cannot open file: {}", camera_id, source)

    elif _is_http(source):
        cap = _try_open(source, "HTTP")
        if cap:
            return cap, source
        log.warning("[{}] HTTP stream unavailable: {}", camera_id, source)

    else:
        log.warning("[{}] Unrecognised source format: {}", camera_id, source)

    # No substitute feeds: a camera that can't be opened shows NO INPUT and the
    # reader retries. Opening another file/device under this camera_id would
    # attribute alerts to the wrong place.
    return None, None
