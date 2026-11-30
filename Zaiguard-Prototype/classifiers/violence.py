"""
classifiers/violence.py — Violence classifier (integration-ready skeleton).

Everything around this class is already wired end to end:
  registry (classifiers/registry.py) → deduplicator → Alerter → alert engine
  pipeline "violence" (thresholds/tiers seeded) → dashboard (icon, colours,
  analytics, filters). Enabling it is a config change:

    # config/thresholds.yaml
    extensions:
      classifiers:
        violence: {enabled: true}
    thresholds:
      violence_min_frames: 5
      violence_score: 0.6
      violence_cooldown_s: 30

What remains is the detection logic in evaluate(): return one Observation per
person track with in_violation=True when the track looks violent (e.g. pose
model, optical-flow motion energy between nearby people). The base class does
the sliding window, cooldown and AlertCandidate. See docs/ADDING_A_PIPELINE.md.
"""

from __future__ import annotations

from classifiers.windowed import Observation, WindowedClassifier
from core.packets import TrackPacket


class ViolenceClassifier(WindowedClassifier):
    event_type = "violence"
    description = "Violence / fight detection"

    def evaluate(self, packet: TrackPacket) -> list[Observation]:
        # TODO(violence owner): replace with the real detector. Until then the
        # classifier observes nothing, so enabling it is safe (never fires).
        return []
