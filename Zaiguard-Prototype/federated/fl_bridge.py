"""
federated/fl_bridge.py

Bridge connecting Zaiguard-Prototype vision pipeline to the Federated Learning node.
1. Receives extracted canine kinematic feature vectors from DogThreatClassifier.
2. Persists them into a thread-safe local buffer (outputs/fl_features.jsonl).
3. Provides model parameter hot-reloading when the central FL server produces a new global model.
"""

from __future__ import annotations

import collections
from datetime import datetime, timezone
import json
from pathlib import Path
import threading
from typing import Any, Optional
import numpy as np

from core.logger import log


class FLFeatureBuffer:
    """Thread-safe circular buffer that collects edge feature vectors for FL training."""

    _instance: Optional["FLFeatureBuffer"] = None
    _lock = threading.Lock()

    def __init__(self, maxlen: int = 1000, storage_path: str = "outputs/fl_features.jsonl") -> None:
        self.maxlen = maxlen
        self.storage_path = Path(storage_path)
        self.storage_path.parent.mkdir(parents=True, exist_ok=True)
        self._buffer: collections.deque[dict[str, Any]] = collections.deque(maxlen=maxlen)
        self._buf_lock = threading.Lock()

    @classmethod
    def get_instance(cls) -> "FLFeatureBuffer":
        with cls._lock:
            if cls._instance is None:
                cls._instance = FLFeatureBuffer()
            return cls._instance

    def add_sample(
        self,
        features: list[float] | np.ndarray,
        label: int,
        metadata: Optional[dict[str, Any]] = None,
    ) -> None:
        """Add a training sample (8-dim feature vector + label 0/1) to the buffer."""
        if isinstance(features, np.ndarray):
            features = features.tolist()

        sample = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "features": [round(float(f), 5) for f in features],
            "label": int(label),
            "metadata": metadata or {},
        }

        with self._buf_lock:
            self._buffer.append(sample)
            try:
                with open(self.storage_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(sample) + "\n")
            except Exception as e:
                log.debug("FLFeatureBuffer append error: {}", e)

    def get_samples(self, limit: int = 100) -> list[dict[str, Any]]:
        """Retrieve recent samples from the buffer."""
        with self._buf_lock:
            return list(self._buffer)[-limit:]

    def count(self) -> int:
        with self._buf_lock:
            return len(self._buffer)


def record_threat_event(
    max_accel: float,
    ar_var: float,
    overlap: bool,
    dog_conf: float,
    person_conf: float,
    dog_area_norm: float,
    person_dist_norm: float,
    motion_energy: float,
    risk_score: int,
    is_confirmed: bool = False,
) -> None:
    """Convenience helper called from DogThreatClassifier to buffer an interaction."""
    # 8-dim vector
    features = [
        float(max_accel),
        float(ar_var),
        1.0 if overlap else 0.0,
        float(dog_area_norm),
        float(person_dist_norm),
        float(dog_conf),
        float(person_conf),
        float(motion_energy),
    ]

    # Label: 1 if high risk/confirmed threat, 0 otherwise
    label = 1 if (is_confirmed or risk_score >= 50 or (overlap and max_accel >= 10.0)) else 0

    FLFeatureBuffer.get_instance().add_sample(
        features=features,
        label=label,
        metadata={"risk_score": risk_score, "overlap": overlap},
    )
