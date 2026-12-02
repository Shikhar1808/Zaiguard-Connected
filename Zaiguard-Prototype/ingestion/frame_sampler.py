"""
ingestion/frame_sampler.py

Single daemon thread — motion gate + rate limiter between raw_frames and sampled_frames.
"""

from __future__ import annotations

import queue
import threading
import time
from collections import defaultdict
from typing import Optional

import cv2
import numpy as np

from core.config_loader import ThresholdConfig
from core.logger import log
from core.packets import FramePacket


class FrameSampler(threading.Thread):
    def __init__(
        self,
        in_queue: queue.Queue,
        out_queue: queue.Queue,
        thresholds: ThresholdConfig,
        stop_event: threading.Event,
        sample_fps: dict[str, int] | None = None,     # per camera; missing = motion_sample_fps
    ) -> None:
        super().__init__(name="frame-sampler", daemon=True)
        self.in_queue    = in_queue
        self.out_queue   = out_queue
        self.thresholds  = thresholds
        self.stop_event  = stop_event
        self._prev_gray: dict[str, Optional[np.ndarray]] = defaultdict(lambda: None)
        self._next_due: dict[str, float] = defaultdict(float)
        self._interval: dict[str, float] = defaultdict(
            lambda: 1.0 / thresholds.motion_sample_fps,
            {cam: 1.0 / fps for cam, fps in (sample_fps or {}).items()},
        )

    def _motion_score(self, camera_id: str, frame: np.ndarray) -> float:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        prev = self._prev_gray[camera_id]
        self._prev_gray[camera_id] = gray
        if prev is None:
            return 255.0
        return float(cv2.absdiff(gray, prev).mean())

    def run(self) -> None:
        log.info(
            "FrameSampler started | motion_threshold={} max_fps={} per camera={}",
            self.thresholds.motion_threshold, self.thresholds.motion_sample_fps,
            {cam: round(1 / i) for cam, i in self._interval.items()},
        )
        total_in = total_out = dropped = reported = 0   # dropped = lost because the backbone is behind

        while not self.stop_event.is_set():
            try:
                packet: FramePacket = self.in_queue.get(timeout=0.5)
            except queue.Empty:
                continue

            total_in += 1
            if total_in % 500 == 0:
                (log.warning if dropped > reported else log.info)(
                    "Sampler | {} in / {} out ({:.1f}% pass) | {} dropped, backbone behind (+{} since last report)",
                    total_in, total_out, total_out / total_in * 100, dropped, dropped - reported,
                )
                reported = dropped
            cam_id = packet.camera_id
            now    = time.monotonic()

            if now < self._next_due[cam_id]:
                continue

            score = self._motion_score(cam_id, packet.frame)
            if score < self.thresholds.motion_threshold:
                log.debug("[{}] dropped — low motion ({:.2f})", cam_id, score)
                continue

            # ponytail: adaptive drop when backbone queue >= 80% full; ceiling: skips low-motion frames under severe overload; upgrade: priority queue
            if self.out_queue.qsize() >= int(self.out_queue.maxsize * 0.8) and score < self.thresholds.motion_threshold * 2.0:
                dropped += 1
                continue

            # Next slot one interval after the previous one (not after "now"), so
            # a 30 fps feed capped at 25 gives ~25, not every 2nd frame (~15).
            # max() stops a long pause from building up a burst of catch-up frames.
            interval = self._interval[cam_id]
            self._next_due[cam_id] = max(self._next_due[cam_id] + interval, now - interval)
            packet.motion_score = round(score, 3)

            try:
                self.out_queue.put_nowait(packet)
                total_out += 1
            except queue.Full:
                dropped += 1
                log.debug("[{}] sampled_frames full — dropped", cam_id)

        log.info("FrameSampler stopped | {} in / {} out / {} dropped (backbone behind)",
                 total_in, total_out, dropped)