"""
tests/test_config_loader.py

Tests for AppConfig validation, in particular:
  - at least 1 enabled camera is required (no upper limit otherwise)
  - schedules must reference a known camera_id
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from core.config_loader import AppConfig, CameraConfig, CameraSchedule


def make_camera(camera_id="cam_01", enabled=True) -> CameraConfig:
    return CameraConfig(camera_id=camera_id, source="device:0", enabled=enabled)


class TestMinimumCameraValidation:

    def test_zero_cameras_rejected(self):
        with pytest.raises(ValidationError, match="No enabled cameras"):
            AppConfig(cameras=[])

    def test_all_disabled_cameras_rejected(self):
        with pytest.raises(ValidationError, match="No enabled cameras"):
            AppConfig(cameras=[make_camera(enabled=False)])

    def test_one_enabled_camera_accepted(self):
        cfg = AppConfig(cameras=[make_camera(enabled=True)])
        assert len(cfg.cameras) == 1

    def test_many_cameras_accepted_no_upper_limit(self):
        cameras = [make_camera(camera_id=f"cam_{i:02d}") for i in range(50)]
        cfg = AppConfig(cameras=cameras)
        assert len(cfg.cameras) == 50

    def test_mix_of_enabled_and_disabled_accepted_if_one_enabled(self):
        cameras = [
            make_camera("cam_01", enabled=False),
            make_camera("cam_02", enabled=False),
            make_camera("cam_03", enabled=True),
        ]
        cfg = AppConfig(cameras=cameras)
        assert len(cfg.cameras) == 3


class TestScheduleCameraReferenceValidation:

    def test_schedule_for_unknown_camera_rejected(self):
        with pytest.raises(ValidationError, match="unknown camera_id"):
            AppConfig(
                cameras=[make_camera("cam_01")],
                schedules=[CameraSchedule(camera_id="cam_99")],
            )

    def test_schedule_for_known_camera_accepted(self):
        cfg = AppConfig(
            cameras=[make_camera("cam_01")],
            schedules=[CameraSchedule(camera_id="cam_01")],
        )
        assert len(cfg.schedules) == 1

    def test_multiple_cameras_multiple_schedules(self):
        cameras = [make_camera("cam_01"), make_camera("cam_02"), make_camera("cam_03")]
        schedules = [
            CameraSchedule(camera_id="cam_01"),
            CameraSchedule(camera_id="cam_02"),
        ]
        cfg = AppConfig(cameras=cameras, schedules=schedules)
        assert len(cfg.cameras) == 3
        assert len(cfg.schedules) == 2

    def test_schedule_for_unconfigured_camera_defaults_unrestricted(self):
        cfg = AppConfig(cameras=[make_camera("cam_01")])
        sched = cfg.schedule_for("cam_99")
        assert sched.restricted is False

class TestDetectPerCamera:
    def test_missing_detect_means_everything(self):
        cfg = AppConfig(cameras=[make_camera("cam_01")])
        assert cfg.detects("cam_01", "violence") and cfg.detects("cam_01", "dog_attack")

    def test_detect_list_limits_classifiers(self):
        cfg = AppConfig(cameras=[CameraConfig(camera_id="c1", source="x", detect=["dog_attack"]),
                                 CameraConfig(camera_id="c2", source="x", detect=[])])
        assert cfg.detects("c1", "dog_attack") and not cfg.detects("c1", "unauth_access")
        assert not cfg.detects("c2", "dog_attack")                   # [] = preview only

    def test_typo_rejected(self):
        with pytest.raises(ValidationError):
            CameraConfig(camera_id="c1", source="x", detect=["dog_atack"])

    def test_unauth_without_schedule_is_always_restricted(self):
        cfg = AppConfig(cameras=[CameraConfig(camera_id="c1", source="x", label="Gate", detect=["unauth_access"]),
                                 CameraConfig(camera_id="c2", source="x", detect=["unauth_access"])],
                        schedules=[CameraSchedule(camera_id="c2", restricted=False)])
        by_cam = {s.camera_id: s for s in cfg.unauth_schedules()}
        assert by_cam["c1"].restricted and by_cam["c1"].allowed == [] and by_cam["c1"].label == "Gate"
        assert by_cam["c2"].restricted is False                      # an explicit schedule wins

    def test_runner_skips_classifiers_not_listed(self):
        import queue
        import threading

        from inference.classifier_runner import ClassifierRunner

        seen = []

        class Clf:
            def __init__(self, name):
                self.event_type = name

            def classify(self, packet):
                seen.append((packet.camera_id, self.event_type))
                return []

            def teardown(self):
                pass

        class P:
            def __init__(self, cam):
                self.camera_id, self.tracks = cam, []

        q_in, stop = queue.Queue(), threading.Event()
        r = ClassifierRunner(q_in, queue.Queue(), stop, detect={"c1": {"dog_attack"}, "c2": None})
        r._classifiers = [Clf("dog_attack"), Clf("unauth_access")]
        q_in.put(P("c1")); q_in.put(P("c2"))
        r.start()
        for _ in range(40):
            if len(seen) >= 3:
                break
            threading.Event().wait(0.05)
        stop.set(); r.join(2)
        assert seen == [("c1", "dog_attack"), ("c2", "dog_attack"), ("c2", "unauth_access")]


class TestScheduleDays:
    def test_weekday_window(self):
        from core.config_loader import TimeWindow
        w = TimeWindow(start=8, end=18, days=["Mon", "tue", "wednesday", "thu", "fri"])
        assert w.days == ["mon", "tue", "wed", "thu", "fri"]
        assert w.is_active(10, 0) and not w.is_active(10, 5)        # Monday yes, Saturday no
        assert w.is_active(10)                                      # no weekday given → hours only

    def test_overnight_window_belongs_to_start_day(self):
        from core.config_loader import TimeWindow
        w = TimeWindow(start=22, end=6, days=["fri"])
        assert w.is_active(23, 4) and w.is_active(3, 5)             # Fri 23:00, Sat 03:00
        assert not w.is_active(3, 4) and not w.is_active(23, 5)     # Fri 03:00 (Thu night), Sat 23:00

    def test_weekend_schedule(self):
        from core.config_loader import TimeWindow
        s = CameraSchedule(camera_id="c", allowed=[TimeWindow(start=8, end=18, days=["mon", "tue", "wed", "thu", "fri"])])
        assert s.is_allowed_now(9, 2) and not s.is_allowed_now(9, 6)

    def test_bad_day_rejected(self):
        from core.config_loader import TimeWindow
        with pytest.raises(ValidationError):
            TimeWindow(start=8, end=18, days=["funday"])


def test_env_found_in_project_root_for_outside_config(tmp_path, monkeypatch):
    import core.config_loader as cl
    root = tmp_path / "repo"
    root.mkdir()
    (root / ".env").write_text("ZG_TEST_KEY=from-root\n")
    monkeypatch.setattr(cl, "_PROJECT_ROOT", root)
    monkeypatch.delenv("ZG_TEST_KEY", raising=False)
    outside = tmp_path / "elsewhere" / "config"
    outside.mkdir(parents=True)
    cl._load_env_file(outside)
    import os
    assert os.environ.pop("ZG_TEST_KEY") == "from-root"


def test_sample_fps_per_camera_falls_back_to_the_global_rate():
    cfg = AppConfig(cameras=[CameraConfig(camera_id="slow", source="x", sample_fps=5),
                             CameraConfig(camera_id="normal", source="x")])
    cfg.thresholds.motion_sample_fps = 25
    assert cfg.sample_fps_by_camera() == {"slow": 5, "normal": 25}
    with pytest.raises(ValidationError):
        CameraConfig(camera_id="c", source="x", sample_fps=0)


def test_tracker_uses_the_cameras_own_frame_rate():
    import queue
    import threading

    from core.config_loader import ThresholdConfig
    from inference.backbone import BackboneInference

    b = BackboneInference(queue.Queue(), queue.Queue(), ThresholdConfig(motion_sample_fps=25),
                          threading.Event(), sample_fps={"slow": 5})
    assert b._get_tracker("slow").max_time_lost == 5        # lost tracks kept ~1 s at either rate
    assert b._get_tracker("other").max_time_lost == 25


def test_ai_frame_rate_never_exceeds_the_camera_cap():
    cfg = AppConfig(cameras=[CameraConfig(camera_id="phone", source="x", fps_cap=15),
                             CameraConfig(camera_id="both", source="x", fps_cap=10, sample_fps=20)])
    cfg.thresholds.motion_sample_fps = 25
    assert cfg.sample_fps_by_camera() == {"phone": 15, "both": 10}
