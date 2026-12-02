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
Which cameras run it: `detect:` per camera in config/cameras.yaml
(inference/classifier_runner.py skips the rest).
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


def _flags(cfg: AppConfig, name: str) -> dict:
    return ((cfg.extensions or {}).get("classifiers", {}) or {}).get(name) or {}


def _labels(cfg: AppConfig) -> dict[str, str]:
    return {c.camera_id: c.label for c in cfg.cameras}


def _dog(cls: type, cfg: AppConfig):
    from federated.threat_head import load_threat_head
    fed = (cfg.extensions or {}).get("federated", {}) or {}
    return cls(cfg.thresholds, threat_head=load_threat_head(cfg), fl_enabled=bool(fed.get("enabled", False)))


def _violence(cls: type, cfg: AppConfig):
    f = _flags(cfg, "violence")
    return cls(
        cfg.thresholds,
        model_path=f.get("model", "models/violence_gru_combined_best.onnx"),
        pose_model_path=f.get("pose_model", "models/yolo11s-pose.onnx"),
        mean_path=f.get("feature_mean", "models/feature_mean_combined.npy"),
        std_path=f.get("feature_std", "models/feature_std_combined.npy"),
        camera_labels=_labels(cfg),
    )


def _road_accident(cls: type, cfg: AppConfig):
    f = _flags(cfg, "road_accident")
    return cls(
        cfg.thresholds,
        model_path=f.get("model", "models/crash_type_model.onnx"),
        camera_labels=_labels(cfg),
    )


REGISTRY: dict[str, ClassifierSpec] = {s.event_type: s for s in (
    ClassifierSpec("unauth_access", "classifiers.unauth_access:UnauthAccessClassifier",
                   "unauth_access", True, lambda cls, cfg: cls(cfg.unauth_schedules(), cfg.thresholds)),
    ClassifierSpec("dog_attack", "classifiers.dog_threat:DogThreatClassifier",
                   "dog_attack", True, _dog),
    ClassifierSpec("violence", "classifiers.violence:ViolenceClassifier",
                   "violence", False, _violence),
    ClassifierSpec("road_accident", "classifiers.road_accident:RoadAccidentClassifier",
                   "accident", False, _road_accident),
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
