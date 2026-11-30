# Adding a pipeline (violence, road accident, …)

ZaiGuard is built so a new anomaly type touches **one classifier file** and a few lines of
config. Everything else — deduplication, alert files, evidence clips, the alert engine's five
layers, tiering, operator review and every dashboard view — already handles any pipeline.

Violence and road-accident are already wired end to end and ship **disabled**; only their
detection logic is missing.

| Layer | What already exists | What you do |
|---|---|---|
| Edge classifier | `classifiers/violence.py`, `classifiers/road_accident.py` (skeletons on `WindowedClassifier`) | implement `evaluate()` |
| Classifier registry | `classifiers/registry.py` lists both, maps `road_accident → accident` for the engine | nothing |
| Edge config | `extensions.classifiers.<name>.enabled` in `config/thresholds.yaml` | set `enabled: true`, tune `<name>_*` |
| Deduplicator | reads `<name>_min_confidence`, `<name>_global_cooldown_s` | optional tuning |
| Evidence | snapshot + WebM clip for every alert | nothing |
| Alert engine | `Pipeline.VIOLENCE`, `Pipeline.ACCIDENT`; thresholds, tiers, similarity seeded | tune in the dashboard |
| Dashboard | icons, labels, colours, filters, analytics for both | nothing |

## 1. Implement the detector

```python
# Zaiguard-Prototype/classifiers/violence.py
class ViolenceClassifier(WindowedClassifier):
    event_type = "violence"

    def evaluate(self, packet):
        people = [t for t in packet.tracks if t.class_label == "person"]
        out = []
        for t in people:
            score = my_violence_score(t, people, packet)       # your model / heuristic, 0–1
            out.append(Observation(track=t, in_violation=score >= 0.5, confidence=score,
                                   extra={"score": round(score, 3)}))
        return out
```

`WindowedClassifier` then confirms over a sliding window, applies a per-track cooldown and
builds the `AlertCandidate` (metadata, embeddings, severity). `extra` is shown on the alert
detail page.

Road accidents need vehicle tracks: add the COCO vehicle classes (2 car, 3 motorcycle, 5 bus,
7 truck) to `ALLOWED_CLASS_IDS` in `inference/backbone.py`.

## 2. Enable and tune

```yaml
# Zaiguard-Prototype/config/thresholds.yaml
thresholds:
  violence_min_frames: 5          # sliding window
  violence_score: 0.6             # fraction of the window that must violate
  violence_cooldown_s: 30         # per track
  violence_min_confidence: 0.5    # deduplicator gate
  violence_global_cooldown_s: 15  # per camera
extensions:
  classifiers:
    violence: {enabled: true}
```

## 3. Tune the engine from the dashboard

Settings → *Violence*: base threshold, de-dup window, escalation step, similarity limit and
severity tiers. Use Analytics → *Confidence & what-if* to see how a threshold would have changed
past alerts before you apply it.

## 4. Brand-new pipeline types

For a type that does not exist yet (say `fire_smoke`):

1. classifier file + one `ClassifierSpec` line in `classifiers/registry.py`;
2. add `FIRE_SMOKE = "fire_smoke"` to `Pipeline` in `ZAIgaurd-alert-engine/models/schemas.py`
   and a row to `threshold_config` / `tier_config` / `suppression_similarity_config`
   (or create them from the dashboard's Settings page);
3. optional: a label and icon in `dashboard-backend/app/registry.py` and
   `dashboard-frontend/src/components/icons.tsx` — without them it shows with a generic icon.

## 5. Test it

`python run_all_tests.py --quick` covers the registry, the windowed base class and the
contract tests (every pipeline the edge can emit must be accepted and configured by the engine).
`Zaiguard-Prototype/tests/test_registry_and_windowed.py` shows how to unit-test a classifier
with synthetic tracks.
