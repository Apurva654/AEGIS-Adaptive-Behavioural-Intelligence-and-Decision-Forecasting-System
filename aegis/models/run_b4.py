"""B4 temporal user-PC graph features, unsupervised scoring, and B3 comparison."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from aegis.adapters.cert import CertAdapter
from aegis.features.temporal_graph import GRAPH_FEATURES, SOURCE_TYPES, build_user_day_graph_features, exact_observable_mask
from aegis.models.b3_isolation_forest import FEATURES as B3_FEATURES
from aegis.models.corrected_b1 import _target_detail_pairs
from aegis.scoring.event_surprise import write_parquet_artifact
from aegis.tokens.split import SplitConfig, assign_splits


class GraphIsolationForest:
    """CPU Isolation Forest with higher scores consistently more anomalous."""

    def __init__(self, feature_columns: list[str], n_estimators: int = 100, contamination: float | str = "auto", seed: int = 17) -> None:
        if not feature_columns:
            raise ValueError("At least one model feature is required")
        self.feature_columns = list(feature_columns)
        self.n_estimators = n_estimators
        self.contamination = contamination
        self.seed = seed
        self.model = IsolationForest(n_estimators=n_estimators, contamination=contamination, random_state=seed, n_jobs=1)

    def fit(self, rows: pd.DataFrame) -> "GraphIsolationForest":
        if "split" not in rows or not rows.split.eq("train").all():
            raise ValueError("B4 models may fit training user-days only")
        if rows.empty:
            raise ValueError("Cannot fit B4 model with no eligible training user-days")
        if missing := set(self.feature_columns) - set(rows.columns):
            raise ValueError(f"Model feature columns missing: {sorted(missing)}")
        if any(column.casefold() in {"label", "scenario", "answer", "stealth"} for column in self.feature_columns):
            raise ValueError("Answer labels cannot be model features")
        self.model.fit(rows[self.feature_columns].to_numpy(dtype=float))
        return self

    def score(self, rows: pd.DataFrame) -> np.ndarray:
        return -self.model.score_samples(rows[self.feature_columns].to_numpy(dtype=float))


def run_b4(
    raw_root: str | Path = "data/raw/cert_r4.2",
    answers_root: str | Path = "data/raw/cert_answers",
    corrected_root: str | Path = "artifacts/results/b1_cert_corrected",
    b3_root: str | Path = "artifacts/results/b3_isolation_forest",
    output_root: str | Path = "artifacts/results/b4_temporal_graph",
    n_estimators: int = 100,
    contamination: float | str = "auto",
    seed: int = 17,
) -> dict[str, Any]:
    started = time.perf_counter()
    corrected, b3, output = Path(corrected_root), Path(b3_root), Path(output_root)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing B4 output directory: {output}")
    if not (corrected / "results.json").is_file() or not (b3 / "evaluation_report.json").is_file():
        raise FileNotFoundError("B4 requires corrected B1 and B3 results")
    b1_result = json.loads((corrected / "results.json").read_text(encoding="utf-8"))
    b3_result = json.loads((b3 / "evaluation_report.json").read_text(encoding="utf-8"))
    if b1_result.get("dataset") != "CERT r4.2" or int(b1_result.get("excluded_train_observables", -1)) != 919:
        raise ValueError("B4 requires corrected CERT r4.2 B1 with the audited 919 exclusions")
    if b3_result.get("config", {}).get("split_boundaries") != b1_result.get("split_boundaries"):
        raise ValueError("B3 and corrected B1 split boundaries differ")

    adapter = CertAdapter(raw_root=raw_root, answers_root=answers_root)
    labels = adapter.load_labels()
    users = adapter._select_users(labels)
    raw = pd.concat([adapter._read_event_file(source, users) for source in SOURCE_TYPES], ignore_index=True)
    raw = raw.sort_values(["ts", "entity_id", "source"], kind="mergesort").reset_index(drop=True)
    details, _, _ = _target_detail_pairs(answers_root)
    observable = exact_observable_mask(raw, details)
    boundaries = b1_result["split_boundaries"]
    split_events = assign_splits(raw, SplitConfig(pd.Timestamp(boundaries["train_end_inclusive"]), pd.Timestamp(boundaries["validation_end_inclusive"])))
    excluded = split_events.split.eq("train") & observable
    if int(excluded.sum()) != 919:
        raise ValueError(f"Expected 919 exact training exclusions, found {int(excluded.sum())}")
    # Validate the event-level policy against corrected B1's source/raw-ID sidecar.
    sidecar = pd.read_parquet(corrected / "exclusion_mask.parquet")
    expected_pairs = set(zip(sidecar.loc[sidecar.excluded_from_fit.astype(bool), "source"].astype(str).str.lower(), sidecar.loc[sidecar.excluded_from_fit.astype(bool), "raw_id"].astype(str)))
    observed_pairs = set(zip(split_events.loc[excluded, "source"].astype(str).str.lower(), split_events.loc[excluded, "_raw_id"].astype(str)))
    if expected_pairs != observed_pairs:
        raise ValueError("B4 exact exclusion pairs differ from corrected B1")
    split_events["_excluded"] = excluded.to_numpy()
    eligible_train_events = split_events.loc[split_events.split.eq("train") & ~split_events._excluded].copy()
    heldout_events = split_events.loc[split_events.split.isin(["validation", "test"])].copy()

    train_graph = build_user_day_graph_features(eligible_train_events.drop(columns="_excluded"), "train")
    heldout_graphs = []
    for split in ("validation", "test"):
        sample = heldout_events.loc[heldout_events.split.eq(split)].drop(columns="_excluded")
        heldout_graphs.append(build_user_day_graph_features(sample, split, eligible_train_events.drop(columns="_excluded")))
    graph_rows = pd.concat([train_graph, *heldout_graphs], ignore_index=True)
    train_keys = ["entity_id", "day"]

    b3_train = pd.read_parquet(b3 / "training_user_day_features.parquet")
    if not _same_keys(train_graph, b3_train):
        raise ValueError("B4 eligible training user-days differ from B3")
    b3_train_features = b3_train[train_keys + B3_FEATURES + ["split"]]
    train_joined = train_graph.merge(b3_train_features, on=train_keys + ["split"], validate="one_to_one")
    model_defs = {
        "graph_only": list(GRAPH_FEATURES),
        "b3_plus_graph": list(B3_FEATURES) + list(GRAPH_FEATURES),
    }
    models = {name: GraphIsolationForest(columns, n_estimators, contamination, seed).fit(
        train_graph if name == "graph_only" else train_joined
    ) for name, columns in model_defs.items()}

    annotation_days = {(str(user), pd.Timestamp(timestamp).floor("D")) for user, timestamp in details.values()}
    scored: dict[str, dict[str, pd.DataFrame]] = {name: {} for name in (*model_defs, "b3_baseline")}
    scored_heldout: dict[str, pd.DataFrame] = {}
    for split in ("validation", "test"):
        graph = graph_rows.loc[graph_rows.split.eq(split)].copy()
        b3_scores = pd.read_parquet(b3 / f"{split}_anomaly_scores.parquet")
        if not _same_keys(graph, b3_scores):
            raise ValueError(f"B4 and B3 {split} user-days differ")
        expected_annotations = b3_scores.set_index(train_keys).exact_annotated_observable.sort_index()
        ours = pd.Series([(str(user), pd.Timestamp(day)) in annotation_days for user, day in zip(graph.entity_id, graph.day, strict=True)], index=pd.MultiIndex.from_frame(graph[train_keys])).sort_index()
        if not ours.equals(expected_annotations.astype(bool)):
            raise ValueError(f"B4 exact annotated user-days differ from B3 on {split}")
        graph["exact_annotated_observable"] = ours.to_numpy()
        joined = graph.merge(b3_scores[train_keys + B3_FEATURES], on=train_keys, validate="one_to_one")
        scored_heldout[split] = joined
        baseline = b3_scores[train_keys + ["split", "anomaly_score", "exact_annotated_observable"]].rename(columns={"anomaly_score": "anomaly_score"})
        scored["b3_baseline"][split] = _rank(baseline)
        for name, model in models.items():
            feature_frame = graph if name == "graph_only" else joined
            result = graph[train_keys + ["split", "exact_annotated_observable"]].copy()
            result["anomaly_score"] = model.score(feature_frame)
            scored[name][split] = _rank(result)

    output.mkdir(parents=True)
    definitions = {
        "scope": "Typed bipartite user-PC graph; no removable-device IDs exist in CERT r4.2 inputs.",
        "edge_types": {"logon": "logon.csv events, activity retained in source data", "device": "device.csv Connect/Disconnect events", "file": "file.csv copy events (adapter activity=copy_removable)"},
        "training_pair_frequency": "eligible training event count for (user, PC), with source typed counts retained during aggregation",
        "new_pair": "pair count is zero in the applicable prior graph; training examples use a strict prior-day prefix; held-out examples use the full frozen eligible training graph",
        "rare_pair": "previously seen pair has exactly one event in the applicable prior graph",
        "pair_rarity": "-log((n+1)/(N+K)); n=prior pair events, N=prior user-PC events, K=prior distinct PCs; unseen user receives rarity 0 and graph_unseen_user=1",
        "temporal_change": "log1p(current-day pair event count) - log1p(training mean daily pair event count); mean uses pair count / prior eligible active user-days; strict prior-day prefix for train examples and frozen full train for validation/test",
        "exclusion": "exact (source, raw_id) indexed-target matches; verify user and timestamp; 919 training events removed before aggregation; validation/test retained",
        "labels": "answer annotations joined only after scoring for observable coverage; never model inputs",
    }
    (output / "feature_definitions.json").write_text(json.dumps(definitions, indent=2) + "\n", encoding="utf-8")
    config = {
        "dataset": "CERT r4.2", "model": "CPU IsolationForest", "n_estimators": n_estimators,
        "contamination": contamination, "seed": seed, "n_jobs": 1,
        "score_direction": "higher anomaly_score is more anomalous; score=-score_samples",
        "graph_features": GRAPH_FEATURES, "b3_features": B3_FEATURES,
        "fit_scope": "eligible training user-days only; graph-only and B3-plus-graph models are separate",
        "heldout_statistics": "frozen eligible training graph; validation/test events never update graph statistics",
        "split_boundaries": boundaries, "exact_excluded_training_events": int(excluded.sum()),
        "training_user_days": len(train_graph), "training_user_days_with_excluded_events_retained": int((
            pd.read_parquet(b3 / "user_day_features.parquet").query("split == 'train'").excluded_event_count.gt(0)
            & pd.read_parquet(b3 / "user_day_features.parquet").query("split == 'train'").eligible_event_count.gt(0)
        ).sum()),
    }
    (output / "training_config.json").write_text(json.dumps(config, indent=2, default=str) + "\n", encoding="utf-8")
    write_parquet_artifact(graph_rows, output / "user_day_graph_features.parquet", "CERT r4.2")
    write_parquet_artifact(train_graph, output / "eligible_training_user_day_graph_features.parquet", "CERT r4.2")
    for name, model in models.items():
        joblib.dump(model, output / f"{name}_isolation_forest.joblib")

    evaluation: dict[str, Any] = {
        "dataset": "CERT r4.2", "status": "completed", "config": config,
        "scored_user_days": {}, "score_distributions": {}, "alert_budgets": {},
        "top_ranked_user_days": {}, "per_user_summaries": {}, "b3_comparison": {},
        "interpretation_limit": "Coverage of exact annotated-observable user-days only; answer details are incomplete and are not exhaustive negative labels.",
    }
    for split in ("validation", "test"):
        keys = ["entity_id", "day"]
        baseline = scored["b3_baseline"][split]
        evaluation["scored_user_days"][split] = len(baseline)
        evaluation["score_distributions"][split] = {"b3_baseline": _distribution(baseline.anomaly_score)}
        for name in (*model_defs, "b3_baseline"):
            frame = scored[name][split]
            write_parquet_artifact(frame, output / name / f"{split}_ranked_user_days.parquet", "CERT r4.2")
            if name != "b3_baseline":
                write_parquet_artifact(frame, output / name / f"{split}_anomaly_scores.parquet", "CERT r4.2")
            evaluation["score_distributions"][split][name] = _distribution(frame.anomaly_score)
            evaluation.setdefault("top_ranked_user_days", {}).setdefault(split, {})[name] = frame.head(25).to_dict("records")
            evaluation.setdefault("per_user_summaries", {}).setdefault(split, {})[name] = _per_user(frame).to_dict("records")
        budgets: dict[str, Any] = {}
        for pct in (1, 5, 10):
            n = max(1, math.ceil(len(baseline) * pct / 100)) if len(baseline) else 0
            selections = {name: set(map(tuple, scored[name][split].head(n)[keys].itertuples(index=False, name=None))) for name in (*model_defs, "b3_baseline")}
            hit_sets = {name: set(map(tuple, scored[name][split].loc[scored[name][split].exact_annotated_observable, keys].itertuples(index=False, name=None))) & selections[name] for name in selections}
            total_annotated = int(baseline.exact_annotated_observable.sum())
            budgets[f"top_{pct}_percent"] = {
                name: {"alerts": n, "annotated_observable_user_days_covered": len(hit_sets[name]),
                       "all_annotated_observable_user_days": total_annotated,
                       "coverage": len(hit_sets[name]) / total_annotated if total_annotated else None}
                for name in selections
            }
            budgets[f"top_{pct}_percent"]["b4_minus_b3"] = {
                name: {"overlap_alerts_with_b3": len(selections[name] & selections["b3_baseline"]),
                       "b4_annotated_days_not_in_b3_alerts": len(hit_sets[name] - hit_sets["b3_baseline"]),
                       "b3_annotated_days_not_in_b4_alerts": len(hit_sets["b3_baseline"] - hit_sets[name]),
                       "coverage_rate_delta": (len(hit_sets[name]) - len(hit_sets["b3_baseline"])) / total_annotated if total_annotated else None}
                for name in model_defs
            }
        evaluation["alert_budgets"][split] = budgets
        evaluation["b3_comparison"][split] = {
            "same_heldout_user_days": True,
            "graph_only_vs_b3": budgets,
            "coverage_improved_at_any_budget": any(
                budgets[key][name]["coverage"] is not None and budgets[key][name]["coverage"] > budgets[key]["b3_baseline"]["coverage"]
                for key in budgets for name in model_defs
            ),
        }
    pd.concat([_per_user(scored[name][split]).assign(model=name, split=split) for name in (*model_defs, "b3_baseline") for split in ("validation", "test")], ignore_index=True).to_csv(output / "per_user_summaries.csv", index=False)
    evaluation["execution_seconds"] = time.perf_counter() - started
    (output / "evaluation_report.json").write_text(json.dumps(evaluation, indent=2, default=str) + "\n", encoding="utf-8")
    _write_report(output / "B4_REPORT.md", evaluation)
    return evaluation


def _same_keys(left: pd.DataFrame, right: pd.DataFrame) -> bool:
    keys = ["entity_id", "day"]
    a = left[keys].copy(); b = right[keys].copy()
    a["entity_id"] = a.entity_id.astype(str); b["entity_id"] = b.entity_id.astype(str)
    a["day"] = pd.to_datetime(a.day, utc=True); b["day"] = pd.to_datetime(b.day, utc=True)
    return len(a) == len(b) and set(map(tuple, a.itertuples(index=False, name=None))) == set(map(tuple, b.itertuples(index=False, name=None)))


def _rank(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.sort_values(["anomaly_score", "entity_id", "day"], ascending=[False, True, True], kind="mergesort").reset_index(drop=True)
    result["rank"] = np.arange(1, len(result) + 1, dtype=np.int64)
    return result


def _distribution(scores: pd.Series) -> dict[str, float]:
    return {name: float(value) for name, value in {"min": scores.min(), "q25": scores.quantile(.25), "median": scores.median(), "mean": scores.mean(), "q75": scores.quantile(.75), "max": scores.max()}.items()}


def _per_user(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.groupby("entity_id", sort=True).agg(
        user_days=("day", "size"), mean_anomaly_score=("anomaly_score", "mean"),
        max_anomaly_score=("anomaly_score", "max"), annotated_observable_user_days=("exact_annotated_observable", "sum"),
    ).reset_index().sort_values("mean_anomaly_score", ascending=False, kind="mergesort")


def _write_report(path: Path, result: dict[str, Any]) -> None:
    lines = [
        "# B4 Temporal Graph Features — CERT r4.2", "",
        "## Scope and feature definitions", "",
        "The graph is bipartite: user nodes connect to PC nodes through source-typed logon, device, and file event edges. CERT r4.2 has no physical removable-device identifier, so no user-device relationship is invented. `id` is a source-local event ID used only for exact annotation exclusion.", "",
        "Training pair frequency is the eligible event count for each user-PC pair, with source counts retained. A new pair has zero events in the applicable prior graph. A rare pair is previously seen exactly once. Smoothed pair rarity is `-log((n+1)/(N+K))`, where n is prior pair events, N is the user's prior user-PC event total, and K is prior distinct PCs. Unseen users receive rarity zero plus an unseen-user indicator.", "",
        "Temporal change is `log1p(current-day pair events) - log1p(training mean daily pair events)`. The mean divides eligible pair count by prior eligible active user-days. Training examples use strict prior-day prefixes; validation/test use the frozen full eligible training graph. Validation/test never update graph statistics.", "",
        "Exact corrected B1 `(source, raw_id)` matches are removed from training before aggregation; matched user and timestamp are verified. Mixed training days are rebuilt from eligible events only. Answer annotations are joined only after scoring. Both Isolation Forest models fit eligible training user-days only.", "",
        "## Evaluation and comparison", "",
        "B3 baseline, graph-only B4, and B3-plus-graph are evaluated on identical held-out user-days at top 1%, 5%, and 10% alert budgets. Coverage counts exact annotated-observable user-days only. Answer details are not exhaustive negative labels; no precision, recall, specificity, or insider-threat detection accuracy is claimed.", "",
        "Coverage comparison for this run:", "",
    ]
    for split in ("validation", "test"):
        improved = []
        worse = []
        for budget, models in result["alert_budgets"][split].items():
            if not budget.startswith("top_"):
                continue
            for name in ("graph_only", "b3_plus_graph"):
                if models[name]["annotated_observable_user_days_covered"] > models["b3_baseline"]["annotated_observable_user_days_covered"]:
                    improved.append(f"{name} {budget}")
                elif models[name]["annotated_observable_user_days_covered"] < models["b3_baseline"]["annotated_observable_user_days_covered"]:
                    worse.append(f"{name} {budget}")
        lines.append(f"- **{split.title()}:** improved versus B3 at {', '.join(improved) if improved else 'no budgets'}; lower at {', '.join(worse) if worse else 'no budgets'}.")
    any_gain = any(
        models[name]["annotated_observable_user_days_covered"] > models["b3_baseline"]["annotated_observable_user_days_covered"]
        for split_budgets in result["alert_budgets"].values() for budget, models in split_budgets.items() if budget.startswith("top_")
        for name in ("graph_only", "b3_plus_graph")
    )
    any_loss = any(
        models[name]["annotated_observable_user_days_covered"] < models["b3_baseline"]["annotated_observable_user_days_covered"]
        for split_budgets in result["alert_budgets"].values() for budget, models in split_budgets.items() if budget.startswith("top_")
        for name in ("graph_only", "b3_plus_graph")
    )
    conclusion = "Coverage differences are mixed across splits and budgets; this run does not show consistent added coverage from graph features." if any_gain and any_loss else (
        "Graph variants cover more annotated-observable user-days than B3 at every reported budget in this run." if any_gain else
        "Neither graph variant improves annotated-observable coverage over B3 at the reported budgets in this run."
    )
    lines += ["", conclusion]
    lines.append("")
    for split in ("validation", "test"):
        lines += [f"### {split.title()}", "", f"Scored user-days: {result['scored_user_days'][split]:,}.", "", "| Budget | Model | Alerts | Observable days covered / total | Coverage | Alert overlap with B3 |", "|---|---|---:|---:|---:|---:|"]
        for budget, models in result["alert_budgets"][split].items():
            if not budget.startswith("top_"):
                continue
            for name in ("b3_baseline", "graph_only", "b3_plus_graph"):
                value = models[name]
                compare = models.get("b4_minus_b3", {}).get(name, {})
                coverage = "n/a" if value["coverage"] is None else f"{value['coverage']:.3f}"
                overlap = "—" if name == "b3_baseline" else str(compare["overlap_alerts_with_b3"])
                lines.append(f"| {budget.replace('_', ' ')} | {name} | {value['alerts']} | {value['annotated_observable_user_days_covered']} / {value['all_annotated_observable_user_days']} | {coverage} | {overlap} |")
        lines += ["", "Score distributions:", "", "| Model | Min | Q25 | Median | Mean | Q75 | Max |", "|---|---:|---:|---:|---:|---:|---:|"]
        for name, values in result["score_distributions"][split].items():
            lines.append(f"| {name} | " + " | ".join(f"{values[key]:.6f}" for key in ("min", "q25", "median", "mean", "q75", "max")) + " |")
        lines.append("")
    lines += ["## Limitations", "", "The data has no removable-device identifier, so device relationship frequency/newness cannot be measured. User-PC event volume may be dominated by repeated file activity. Rare means exactly one prior event; it is a fixed unsupervised definition, not label-tuned. Added annotation coverage is only an exploratory signal because answer details are incomplete.", "", "## Test outcomes", ""]
    if result.get("test_outcomes"):
        lines.extend(f"- **{name}:** {value}" for name, value in result["test_outcomes"].items())
    else:
        lines.append("Test outcomes are recorded after the B4 model run.")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    print(json.dumps(run_b4(), indent=2, default=str))
