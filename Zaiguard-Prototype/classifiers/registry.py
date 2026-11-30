"""
classifiers/registry.py

Single list of every event classifier the prototype knows about.

Adding a pipeline = one entry here + the classifier file. core/pipeline.py
builds whatever is enabled, the deduplicator and Alerter are generic, and
`engine_pipeline` is the name the alert engine (and dashboard) uses.

Enable / disable in config/thresholds.yaml:
    extensions:
      classifiers:
        violence: {enabled: true}
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Any, Callable

from core.config_loader import AppConfig
from core.logger import log


@dataclass(frozen=True)
class ClassifierSpec:
    event_type: str            # prototype event type (AlertCandidate.event_type)
    import_path: str           # "module:ClassName"
    engine_pipeline: str       # alert engine Pipeline value
    default_enabled: bool
    build: Callable[[type, AppConfig], Any]


def _dog(cls: type, cfg: AppConfig):
    from federated.threat_head import load_threat_head
    return cls(cfg.thresholds, threat_head=load_threat_head(cfg))


REGISTRY: dict[str, ClassifierSpec] = {s.event_type: s for s in (
    ClassifierSpec("unauth_access", "classifiers.unauth_access:UnauthAccessClassifier",
                   "unauth_access", True, lambda cls, cfg: cls(cfg.schedules, cfg.thresholds)),
    ClassifierSpec("dog_attack", "classifiers.dog_threat:DogThreatClassifier",
                   "dog_attack", True, _dog),
    ClassifierSpec("violence", "classifiers.violence:ViolenceClassifier",
                   "violence", False, lambda cls, cfg: cls(cfg.thresholds)),
    ClassifierSpec("road_accident", "classifiers.road_accident:RoadAccidentClassifier",
                   "accident", False, lambda cls, cfg: cls(cfg.thresholds)),
)}


def engine_pipeline_for(event_type: str) -> str:
    """Prototype event type -> alert engine pipeline name."""
    spec = REGISTRY.get(event_type)
    return spec.engine_pipeline if spec else event_type


def is_enabled(spec: ClassifierSpec, cfg: AppConfig) -> bool:
    flags = (cfg.extensions or {}).get("classifiers", {}) or {}
    return bool((flags.get(spec.event_type) or {}).get("enabled", spec.default_enabled))


def load_class(spec: ClassifierSpec) -> type:
    module, name = spec.import_path.split(":")
    return getattr(importlib.import_module(module), name)


def build_classifiers(cfg: AppConfig) -> list[Any]:
    out = []
    for spec in REGISTRY.values():
        if is_enabled(spec, cfg):
            out.append(spec.build(load_class(spec), cfg))
        else:
            log.info("Classifier disabled in config: {}", spec.event_type)
    return out
