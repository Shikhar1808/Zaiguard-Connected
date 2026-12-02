"""FrameSampler keeps the configured rate for feeds faster than the cap."""

import queue
import threading
from unittest import mock

import numpy as np

from core.config_loader import ThresholdConfig
from core.packets import FramePacket
from ingestion.frame_sampler import FrameSampler


def test_30fps_feed_capped_at_25_gives_about_25():
    cfg = ThresholdConfig(motion_sample_fps=25, motion_threshold=0.0)
    q_in, q_out, stop = queue.Queue(), queue.Queue(maxsize=1000), threading.Event()
    s = FrameSampler(q_in, q_out, cfg, stop)
    clock = iter([i / 30 for i in range(300)])               # 10 s of a 30 fps camera
    for i in range(300):
        q_in.put(FramePacket(camera_id="c", frame_id=i, timestamp=i / 30,
                             frame=np.full((8, 8, 3), i % 255, np.uint8)))
    with mock.patch("ingestion.frame_sampler.time.monotonic", side_effect=lambda: next(clock, 99.0)):
        s.start()
        while not q_in.empty():
            threading.Event().wait(0.01)
        stop.set()
        s.join(2)
    assert 240 <= q_out.qsize() <= 260                       # ~25 fps, was ~150 (every 2nd frame)


def test_full_queue_counts_as_dropped_not_out():
    cfg = ThresholdConfig(motion_sample_fps=25, motion_threshold=0.0)
    q_in, q_out, stop = queue.Queue(), queue.Queue(maxsize=10), threading.Event()   # nobody reads q_out
    s = FrameSampler(q_in, q_out, cfg, stop)
    clock = iter([i * 0.1 for i in range(1, 501)])           # slow feed: every frame is due
    for i in range(500):
        q_in.put(FramePacket(camera_id="c", frame_id=i, timestamp=i * 0.1,
                             frame=np.zeros((8, 8, 3), np.uint8)))
    with mock.patch("ingestion.frame_sampler.time.monotonic", side_effect=lambda: next(clock, 99.0)), \
            mock.patch("ingestion.frame_sampler.log") as log:
        s.start()
        while not q_in.empty():
            threading.Event().wait(0.01)
        stop.set()
        s.join(2)
    assert q_out.qsize() == 10
    assert log.info.call_args.args[1:] == (500, 10, 490)     # in / out / dropped
    assert log.warning.call_args.args[1:3] == (500, 10)      # the periodic report warns


def test_each_camera_is_sampled_at_its_own_rate():
    cfg = ThresholdConfig(motion_sample_fps=25, motion_threshold=0.0)
    q_in, q_out, stop = queue.Queue(), queue.Queue(maxsize=1000), threading.Event()
    s = FrameSampler(q_in, q_out, cfg, stop, sample_fps={"slow": 5})
    clock = iter([i / 30 for i in range(300) for _ in range(2)])      # 10 s, two 30 fps cameras
    for i in range(300):
        for cam in ("slow", "fast"):
            q_in.put(FramePacket(camera_id=cam, frame_id=i, timestamp=i / 30,
                                 frame=np.zeros((8, 8, 3), np.uint8)))
    with mock.patch("ingestion.frame_sampler.time.monotonic", side_effect=lambda: next(clock, 99.0)):
        s.start()
        while not q_in.empty():
            threading.Event().wait(0.01)
        stop.set()
        s.join(2)
    cams = [q_out.get().camera_id for _ in range(q_out.qsize())]
    assert 48 <= cams.count("slow") <= 52 and 240 <= cams.count("fast") <= 260
