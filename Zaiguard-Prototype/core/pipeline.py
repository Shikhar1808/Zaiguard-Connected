"""
core/pipeline.py

Wires every pipeline stage. The only place threads are created and joined.

Multi-camera
------------
No hard upper limit on camera count — start_readers() spawns one
CameraReader thread per enabled camera, and PreviewRenderer creates one
window per enabled camera. A shared CameraStatus board lets the preview
show a NO INPUT placeholder for any camera whose source (RTSP / file /
HTTP / device fallback chain) could not be opened.

Minimum 1 camera is enforced at config-load time (core/config_loader.py).
"""

from __future__ import annotations

import threading
import time

from classifiers.registry import REGISTRY, build_classifiers, is_enabled
from core.config_loader import AppConfig
from core.logger import log
from core.queue_bus import QueueBus
from inference.backbone import BackboneInference
from inference.classifier_runner import ClassifierRunner
from ingestion.frame_sampler import FrameSampler
from ingestion.rtsp_reader import CameraStatus, start_readers
from postproc.alerter import Alerter
from postproc.deduplicator import Deduplicator
from postproc.evidence import EvidenceRecorder
from postproc.preview import PreviewRenderer
from postproc.storage_cleanup import StorageCleanup


class Pipeline:
    def __init__(self, config: AppConfig) -> None:
        self.config       = config
        self.stop_event    = threading.Event()
        self.bus            = QueueBus(maxsize=config.queue_maxsize)
        self.status_board   = CameraStatus()
        self._threads: list[threading.Thread] = []
        self._readers: list[threading.Thread] = []
        self._preview: PreviewRenderer | None = None

    def _build(self) -> None:
        cfg = self.config
        ev  = self.stop_event
        bus = self.bus

        sample_fps = cfg.sample_fps_by_camera()
        for cam in cfg.cameras:
            # These count frames or measure movement per frame, so fewer frames changes their results.
            affected = [n for n in ("violence", "dog_attack", "road_accident")
                        if is_enabled(REGISTRY[n], cfg) and cfg.detects(cam.camera_id, n)]
            if cam.enabled and affected and sample_fps[cam.camera_id] < cfg.thresholds.motion_sample_fps:
                log.warning("[{}] AI frame rate {} fps (sample_fps/fps_cap) is below motion_sample_fps={} — results may change for {}; "
                            "test at this rate or remove them from `detect:`", cam.camera_id,
                            sample_fps[cam.camera_id], cfg.thresholds.motion_sample_fps, affected)

        # Evidence (snapshots/clips) + live camera status for the dashboard —
        # runs with or without the preview window.
        self.evidence = EvidenceRecorder(
            config=cfg,
            alert_queue=bus.evidence_alerts,
            stop_event=ev,
            output_dir=cfg.alert_output_dir,
            status_board=self.status_board,
        )

        self.sampler = FrameSampler(
            in_queue=bus.raw_frames,
            out_queue=bus.sampled_frames,
            thresholds=cfg.thresholds,
            stop_event=ev,
            sample_fps=sample_fps,
        )
        self.backbone = BackboneInference(
            in_queue=bus.sampled_frames,
            out_queue=bus.tracks,
            thresholds=cfg.thresholds,
            stop_event=ev,
            preview_queue=bus.preview_frames,
            frame_sink=self.evidence.push,
            sample_fps=sample_fps,
        )
        self.runner = ClassifierRunner(
            in_queue=bus.tracks,
            out_queue=bus.alert_candidates,
            stop_event=ev,
            detect={c.camera_id: (set(c.detect) if c.detect is not None else None)
                    for c in cfg.cameras},
        )
        # Every enabled classifier from classifiers/registry.py
        for clf in build_classifiers(cfg):
            self.runner.register(clf)

        self.dedup = Deduplicator(
            in_queue=bus.alert_candidates,
            out_queue=bus.confirmed_alerts,
            stop_event=ev,
            thresholds=cfg.thresholds,
            output_dir=cfg.alert_output_dir,
            save_clips=cfg.save_clips,
            preview_alert_queue=bus.preview_alerts,
            evidence_queue=bus.evidence_alerts,
        )
        self.alerter = Alerter(
            in_queue=bus.confirmed_alerts,
            stop_event=ev,
            output_dir=cfg.alert_output_dir,
            config=cfg,
        )
        self.cleanup = StorageCleanup(
            stop_event=ev,
            output_dir=cfg.alert_output_dir,
            retention_days=cfg.retention_days,
        )

        self._threads = [
            self.sampler, self.backbone,
            self.runner, self.dedup, self.alerter,
            self.evidence, self.cleanup,
        ]

        self._preview = PreviewRenderer(
            config=cfg,
            preview_queue=bus.preview_frames,
            alert_queue=bus.preview_alerts,
            output_dir=cfg.alert_output_dir,
            status_board=self.status_board,
        )

    def start(self) -> None:
        log.info("Pipeline starting …")
        self._build()
        for t in self._threads:
            t.start()
        self._readers = start_readers(
            cameras=self.config.cameras,
            out_queue=self.bus.raw_frames,
            stop_event=self.stop_event,
            status_board=self.status_board,
        )
        log.info(
            "Pipeline running | cameras={} classifiers={}",
            len(self._readers), len(self.runner._classifiers),
        )

    def stop(self) -> None:
        log.info("Pipeline stopping …")
        self.stop_event.set()
        if self._preview:
            self._preview.close()
        # One shared deadline: a reader stuck opening a camera must not make
        # shutdown take 5 s per thread (all threads are daemons anyway).
        deadline = time.monotonic() + 5.0
        for t in self._threads + self._readers:
            t.join(timeout=max(0.0, deadline - time.monotonic()))
        log.info("Pipeline stopped")

    def run_with_preview(self) -> None:
        """
        Blocks the MAIN thread running the OpenCV window loop.
        Must be called from main thread on Windows/macOS.
        """
        assert self._preview is not None
        log.info("Preview active — press Q or Esc to quit")
        try:
            while not self.stop_event.is_set():
                if not self._preview.update():
                    log.info("Preview window closed by user")
                    break
        except KeyboardInterrupt:
            log.info("KeyboardInterrupt — shutting down")

    def wait(self) -> None:
        """Headless mode — no preview window."""
        try:
            while not self.stop_event.is_set():
                time.sleep(0.5)
        except KeyboardInterrupt:
            log.info("KeyboardInterrupt — shutting down")