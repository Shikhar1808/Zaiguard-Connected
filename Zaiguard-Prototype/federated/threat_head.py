"""
federated/threat_head.py

Uses the federated-learning model inside the live prototype.

The FL server (FL-Project/src/fl/fl_server.py) exports the latest global
CanineThreatHead after every round to:
    Zaiguard-Prototype/models/fl/canine_threat_head.pt
This module loads that file, hot-reloads it whenever the FL server writes a
newer round, and scores the same 8-dim behaviour vector the FL bridge records
(federated/fl_bridge.py). DogThreatClassifier blends the probability into its
alert confidence, so better federated rounds -> better-calibrated alerts.

If torch or the file is missing the classifier simply runs rule-only.

Config (thresholds.yaml → extensions.federated):
    use_head: true          enable/disable the model in the live pipeline
    head_model: models/fl/canine_threat_head.pt
    head_weight: 0.4        share of the final confidence taken from the model
"""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

from core.logger import log

PROTO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_HEAD = "models/fl/canine_threat_head.pt"
_RELOAD_CHECK_S = 5.0


def _build_net():
    """Same architecture as FL-Project/src/fl/models.py::CanineThreatHead."""
    import torch.nn as nn
    import torch.nn.functional as F

    class CanineThreatHead(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc1 = nn.Linear(8, 32)
            self.norm1 = nn.BatchNorm1d(32)
            self.drop1 = nn.Dropout(p=0.10)
            self.fc2 = nn.Linear(32, 16)
            self.drop2 = nn.Dropout(p=0.05)
            self.out = nn.Linear(16, 2)

        def forward(self, x):
            h = F.relu(self.fc1(x))
            if h.shape[0] > 1:
                h = self.norm1(h)
            h = self.drop1(h)
            h = F.relu(self.fc2(h))
            return self.out(self.drop2(h))

    return CanineThreatHead()


class ThreatHeadModel:
    """Thread-safe, hot-reloading wrapper around the FL global model."""

    def __init__(self, path: str | Path, weight: float = 0.4) -> None:
        p = Path(path)
        self.path = p if p.is_absolute() else PROTO_ROOT / p
        self.weight = max(0.0, min(1.0, float(weight)))
        self._net = None
        self._mtime = 0.0
        self._checked = 0.0
        self._lock = threading.Lock()
        self.loaded_at: float | None = None
        self._maybe_reload(force=True)

    @property
    def available(self) -> bool:
        return self._net is not None

    def _maybe_reload(self, force: bool = False) -> None:
        now = time.monotonic()
        if not force and now - self._checked < _RELOAD_CHECK_S:
            return
        self._checked = now
        try:
            mtime = self.path.stat().st_mtime
        except OSError:
            return
        if mtime <= self._mtime:
            return
        try:
            import torch
            net = _build_net()
            net.load_state_dict(torch.load(self.path, map_location="cpu", weights_only=True))
            net.eval()
        except Exception as exc:  # corrupt / partial write / arch mismatch
            log.warning("FL threat head not loaded ({}): {}", self.path, exc)
            return
        with self._lock:
            self._net, self._mtime, self.loaded_at = net, mtime, time.time()
        log.info("FL threat head {} | {}", "reloaded" if not force else "loaded", self.path)

    def predict_proba(self, features: list[float]) -> float | None:
        """P(threat) for one 8-dim feature vector, or None if no model."""
        self._maybe_reload()
        with self._lock:
            net = self._net
        if net is None:
            return None
        import torch
        with torch.no_grad():
            logits = net(torch.tensor([features], dtype=torch.float32))
            return float(torch.softmax(logits, dim=1)[0, 1])

    def blend(self, rule_confidence: float, features: list[float]) -> tuple[float, float | None]:
        """Final confidence = (1-w)·rule + w·model. Returns (confidence, model_p)."""
        p = self.predict_proba(features)
        if p is None:
            return rule_confidence, None
        return (1 - self.weight) * rule_confidence + self.weight * p, p


def load_threat_head(cfg: Any) -> ThreatHeadModel | None:
    """Build the model from AppConfig, or None if disabled."""
    fed = (getattr(cfg, "extensions", {}) or {}).get("federated", {}) or {}
    if not fed.get("use_head", True):
        return None
    return ThreatHeadModel(fed.get("head_model", DEFAULT_HEAD), fed.get("head_weight", 0.4))
