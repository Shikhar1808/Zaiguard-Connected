"""
tests/test_source_fallback.py

allow_fallback=False must keep a camera on its own source: an unreachable
camera shows NO INPUT instead of silently opening a recording or a local
webcam under its name.
"""

from __future__ import annotations

from unittest.mock import patch

from core.config_loader import CameraConfig
from ingestion import source_resolver as sr


def test_fallback_disabled_never_scans_devices(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "recordings").mkdir()
    (tmp_path / "recordings" / "x.mp4").write_bytes(b"")
    with patch.object(sr, "_try_open", return_value=None) as opened, \
         patch.object(sr, "_scan_devices") as scan:
        assert sr.resolve_source("rtsp://127.0.0.1:1/x", "cam", allow_fallback=False) == (None, None)
    scan.assert_not_called()
    assert all("fallback" not in str(c.args[1]) for c in opened.call_args_list)


def test_fallback_enabled_keeps_original_behaviour(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    sentinel = object()
    with patch.object(sr, "_try_open", return_value=None), \
         patch.object(sr, "_scan_devices", return_value=(sentinel, "device:0")) as scan:
        assert sr.resolve_source("rtsp://127.0.0.1:1/x", "cam") == (sentinel, "device:0")
    scan.assert_called_once()


def test_camera_config_default_is_backward_compatible():
    assert CameraConfig(camera_id="c", source="x").allow_fallback is True
    assert CameraConfig(camera_id="c", source="x", allow_fallback=False).allow_fallback is False
