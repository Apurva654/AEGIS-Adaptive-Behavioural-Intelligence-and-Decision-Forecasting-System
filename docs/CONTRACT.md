# AEGIS data and plugin contract

This contract is the shared boundary between adapters, modeling, scoring, evaluation, evidence, and the UI. It is intentionally small for the prototype. A score describes observed behaviour for triage; it does not establish guilt. A human analyst decides what action, if any, is appropriate.

## Provenance

Every artifact must expose a dataset marker. For Parquet artifacts, the marker is the file metadata key `dataset`; JSON artifacts must contain a top-level `dataset` field. Allowed values are `CERT r4.2`, `LANL`, `SIMULATED`, or `MOCK` (the mock generator writes `mock` as the machine-readable value and its source is `MOCK`). Runtime code is offline: no network calls or authentication.

## Canonical tables

All timestamps are timezone-aware UTC. `attrs` is a JSON object serialized as a string in tabular artifacts.

### `events`

Columns: `ts`, `entity_id`, `source`, `host`, `activity`, `attrs`, `dataset`.

Types: timestamp, string, string, string, string, JSON string, string. `source` is a provenance label such as `CERT r4.2`, `LANL`, `SIMULATED`, or `MOCK`.

### `labels`

Columns: `entity_id`, `start`, `end`, `scenario`, `stealth`.

Types: string, timestamp, timestamp, string, boolean. Labels are read only by `aegis/evaluation`; they must never be model features.

## Derived artifacts

Each table uses exactly the columns listed below.

| Artifact | Columns | Types |
| --- | --- | --- |
| `tokens` | `ts`, `entity_id`, `token_id`, `token_str`, `gap_seconds`, `split` | timestamp, string, int64, string, float64, string |
| `scores_event` | `ts`, `entity_id`, `token_id`, `p_actual`, `surprise` | timestamp, string, int64, float64, float64 |
| `scores_day` | `entity_id`, `day`, `seq_score`, `if_score`, `risk`, `rank`, `top_reason` | string, timestamp, float64, float64, float64, int64, string |
| `forecasts` | `entity_id`, `ts`, `rank`, `token_str`, `prob` | string, timestamp, int64, string, float64 |
| `results.json` | `dataset`, plus computed run summary fields | JSON object | JSON object |
| `models/` | model-specific files; each file must include `dataset` metadata | model-specific | model-specific |

`rank` is one-based. `prob` and `p_actual` are in [0, 1]. `risk` is a behaviour triage score, not a probability of wrongdoing.

## Time split

All vocabularies, statistics, scalers, and models are fit on training data only. Validation and test periods are strictly later than the training period. Labels are not used in feature construction.

## Plugin interfaces

The canonical Python interfaces live in `aegis/core/interfaces.py` and use these exact names:

- `DatasetAdapter`: `load_events()` and `load_labels()`.
- `Tokenizer`: `fit(events)` and `transform(events)`.
- `SequenceModel`: `fit(tokens)` and `predict_next(sequence)`.
- `AnomalyScorer`: `fit(features)` and `score(features)`.
- `RiskCombiner`: `combine(seq_score, if_score)`.
- `EvidenceBuilder`: `build(entity_id, scores, forecasts)`.

Implementations should be registered by stable name through `aegis.core.registry.Registry`. Real adapters and models are intentionally not part of the foundation.

