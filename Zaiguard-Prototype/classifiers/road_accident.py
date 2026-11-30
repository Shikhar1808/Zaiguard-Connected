"""
classifiers/road_accident.py — Road-accident classifier (integration-ready skeleton).

Wired end to end like classifiers/violence.py. The prototype's event type is
"road_accident"; the alert engine calls the same pipeline "accident" — the
registry maps between them, so nothing else needs to know.

Enable with:

    extensions:
      classifiers:
        road_accident: {enabled: true}
    thresholds:
      road_accident_min_frames: 5
      road_accident_score: 0.6

What remains is evaluate(): judge vehicle tracks (needs the backbone to keep
car/bus/truck/motorcycle classes — see inference/backbone.py ALLOWED_CLASS_IDS)
using trajectory history, closing speed and bounding-box overlap.
See docs/ADDING_A_PIPELINE.md.
"""

from __future__ import annotations

from classifiers.windowed import Observation, WindowedClassifier
from core.packets import TrackPacket


class RoadAccidentClassifier(WindowedClassifier):
    event_type = "road_accident"
    description = "Road accident / vehicle collision detection"

    def evaluate(self, packet: TrackPacket) -> list[Observation]:
        # TODO(road-accident owner): replace with the real detector.
        return []
