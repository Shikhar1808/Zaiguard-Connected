"""
Pipeline registry — how each anomaly type is presented in the dashboard.

The set of pipelines is DATA-driven: anything the alert engine has config for
(threshold_config) or has produced alerts for shows up automatically. This
table only adds presentation (label, icon, accent). A pipeline that is not
listed still works everywhere with a generic label and icon — adding
violence or a road-accident pipeline needs no dashboard change at all.

`prototype_event` is the prototype's classifier name when it differs from the
engine's pipeline name (Zaiguard-Prototype/classifiers/registry.py).
"""

from __future__ import annotations

PIPELINES: dict[str, dict] = {
    "unauth_access": {
        "label": "Unauthorized access",
        "short": "Intrusion",
        "icon": "unauth",
        "accent": "teal",
        "description": "A person on a camera outside its allowed access hours.",
        "prototype_event": "unauth_access",
    },
    "dog_attack": {
        "label": "Dog attack",
        "short": "Canine threat",
        "icon": "dog",
        "accent": "pink",
        "description": "A dog lunging at, or thrashing near, a person.",
        "prototype_event": "dog_attack",
    },
    "violence": {
        "label": "Violence",
        "short": "Violence",
        "icon": "violence",
        "accent": "brown",
        "description": "Aggressive physical interaction between people.",
        "prototype_event": "violence",
    },
    "accident": {
        "label": "Road accident",
        "short": "Accident",
        "icon": "accident",
        "accent": "slate",
        "description": "A vehicle collision or crash.",
        "prototype_event": "road_accident",
    },
}

# Engine-internal aliases that should never appear as their own pipeline.
HIDDEN = {"trespassing"}


def describe(pipeline: str) -> dict:
    meta = PIPELINES.get(pipeline)
    if meta:
        return {"id": pipeline, **meta}
    label = pipeline.replace("_", " ").strip().capitalize()
    return {"id": pipeline, "label": label, "short": label, "icon": "generic",
            "accent": "grey", "description": "", "prototype_event": pipeline}
