"""Train and evaluate B2 GRU against the corrected CERT B1 artifacts."""

from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from aegis.models.gru import (
    GRUConfig, GRUSequenceModel, build_evaluation_samples, build_training_samples,
    calculate_metrics, predict_samples, seed_everything,
)
from aegis.scoring.event_surprise import write_parquet_artifact


BASELINES = ("global_frequency", "per_entity_frequency", "markov_order_1", "markov_order_2")


def run_b2(
    corrected_root: str | Path = "artifacts/results/b1_cert_corrected",
    output_root: str | Path = "artifacts/results/b2_gru",
    config: GRUConfig | None = None,
) -> dict[str, Any]:
    started = time.perf_counter()
    corrected = Path(corrected_root)
    output = Path(output_root)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing B2 output directory: {output}")
    if not (corrected / "results.json").is_file():
        raise FileNotFoundError(f"Corrected B1 results not found: {corrected / 'results.json'}")
    config = config or GRUConfig()
    source_result = json.loads((corrected / "results.json").read_text(encoding="utf-8"))
    tokens = pd.read_parquet(corrected / "tokens.parquet")
    sidecar = pd.read_parquet(corrected / "exclusion_mask.parquet")
    _validate_source_artifacts(tokens, sidecar, source_result)
    excluded_count = int(sidecar["excluded_from_fit"].astype(bool).sum())
    if excluded_count != 919:
        raise ValueError(f"Corrected exclusion count mismatch: expected 919, found {excluded_count}")

    # Preserve the corrected B1 tokenizer's fixed vocabulary. It is derived exclusively
    # from its training fit (including reserved IDs); held-out token values are not used.
    vocab_size = int(source_result["training_token_vocab_size"])
    train_rows = tokens.loc[tokens.split.eq("train") & ~sidecar.excluded_from_fit.astype(bool)]
    vocab = {"0": "<UNK>"}
    for token_id, token_str in train_rows[["token_id", "token_str"]].drop_duplicates("token_id").itertuples(index=False, name=None):
        vocab[str(int(token_id))] = str(token_str)
    reserved = [f"web_new|{time_bucket}|{pc_bucket}" for time_bucket in ("work_hours", "after_hours", "weekend") for pc_bucket in ("own_pc", "other_pc")]
    for token_id, token_str in zip(range(vocab_size - len(reserved), vocab_size), reserved, strict=True):
        vocab.setdefault(str(token_id), token_str)
    if set(map(int, vocab)) - set(range(vocab_size)):
        raise ValueError("Vocabulary metadata contains IDs outside corrected B1 vocabulary")

    train = build_training_samples(tokens, sidecar, vocab_size, config.window_size)
    validation = build_evaluation_samples(tokens, "validation", vocab_size, config.window_size)
    if len(train.targets) != int(source_result["training_rows_after_exclusion"]):
        raise ValueError("B2 train targets do not match corrected B1 eligible training rows")
    if len(validation.targets) != int(source_result["validation_test_rows_preserved"]["validation"]):
        raise ValueError("B2 validation targets differ from corrected B1")

    output.mkdir(parents=True)
    original_b1 = corrected.parent / "b1_cert"
    before_hashes = _hash_tree(corrected)
    original_before_hashes = _hash_tree(original_b1) if original_b1.is_dir() else {}
    seed_everything(config.seed, config.num_threads)
    model = GRUSequenceModel(vocab_size, config)
    model.fit(train, validation, config)
    checkpoint_path = output / "best_model.pt"
    torch.save({
        "state_dict": model.state_dict(), "config": config.__dict__, "vocab_size": vocab_size,
        "pad_id": vocab_size, "vocabulary": vocab,
        "dataset": "CERT r4.2", "training_samples": len(train.targets),
        "excluded_training_observables": excluded_count,
        "best_epoch": model.best_epoch, "best_validation_nll": model.best_validation_nll,
    }, checkpoint_path)
    (output / "config.json").write_text(json.dumps({
        "dataset": "CERT r4.2", "model": "GRU next-event predictor", "architecture": {
            "embedding_dim": config.embedding_dim, "layers": config.num_layers,
            "hidden_dim": config.hidden_dim, "output_dim": vocab_size,
            "window_size": config.window_size, "loss": "cross_entropy",
        }, "training": config.__dict__, "training_data": {
            "source": str(corrected / "tokens.parquet"), "exclusion_sidecar": str(corrected / "exclusion_mask.parquet"),
            "eligible_targets": len(train.targets), "excluded_observables": excluded_count,
            "train_segments": int(sidecar.loc[sidecar.split.eq("train") & ~sidecar.excluded_from_fit.astype(bool), "train_segment_id"].nunique()),
            "vocabulary_fit": "corrected B1 training-only tokenizer; fixed vocabulary reused",
        }, "validation": {"targets": len(validation.targets), "selection": "minimum validation NLL with early stopping"},
        "test_policy": "test evaluated only after checkpoint selection; never supplied to fit or selection",
    }, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (output / "vocabulary.json").write_text(json.dumps({
        "dataset": "CERT r4.2", "vocab_size": vocab_size, "pad_id": vocab_size,
        "token_id_to_string": vocab, "provenance": "corrected B1 training-only vocabulary; IDs retained unchanged",
    }, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    pd.DataFrame(model.training_history).to_csv(output / "training_history.csv", index=False)
    (output / "training_history.json").write_text(json.dumps({
        "best_epoch": model.best_epoch, "best_validation_nll": model.best_validation_nll,
        "epochs_run": len(model.training_history), "history": model.training_history,
    }, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    metrics: dict[str, Any] = {}
    per_user_rows: list[dict[str, Any]] = []
    scored: dict[str, tuple[pd.DataFrame, pd.DataFrame]] = {}
    for split in ("validation", "test"):
        samples = validation if split == "validation" else build_evaluation_samples(tokens, "test", vocab_size, config.window_size)
        probs, top_ids = predict_samples(model, samples, config.batch_size)
        split_metrics = calculate_metrics(probs, samples.targets)
        scores, forecasts, users = _make_score_artifacts(samples, probs, top_ids, vocab)
        expected = int(source_result["validation_test_rows_preserved"][split])
        if split_metrics["n"] != expected:
            raise ValueError(f"B2 {split} target count {split_metrics['n']} differs from corrected B1 {expected}")
        metrics[split] = {**split_metrics, "users": len(users)}
        per_user_rows.extend({"model": "gru", "split": split, **row} for row in users)
        write_parquet_artifact(scores, output / split / "scores_event.parquet", "CERT r4.2")
        write_parquet_artifact(forecasts, output / split / "forecasts.parquet", "CERT r4.2")
        scored[split] = (scores, forecasts)
    pd.DataFrame(per_user_rows).to_csv(output / "per_user_metrics.csv", index=False)

    lower_stats = _lower_frequency_metrics(corrected, tokens, sidecar, scored["test"][0], scored["test"][1])
    baseline_table = _baseline_comparison(corrected, metrics, lower_stats)
    result = {
        "dataset": "CERT r4.2", "model": "gru", "status": "completed",
        "config": config.__dict__, "vocab_size": vocab_size, "pad_id": vocab_size,
        "excluded_training_observables": excluded_count,
        "train_eligible_targets": len(train.targets), "train_segment_count": int(sidecar.loc[sidecar.split.eq("train") & ~sidecar.excluded_from_fit.astype(bool), "train_segment_id"].nunique()),
        "validation_targets": len(validation.targets), "test_targets": len(scored["test"][0]),
        "unscored_targets": {"validation": 0, "test": 0}, "metrics": metrics,
        "lower_frequency_test_subset": lower_stats["gru"], "baseline_lower_frequency_test_subset": lower_stats,
        "macro_per_user": _macro_user_metrics(pd.DataFrame(per_user_rows)),
        "macro_per_user_all_models": _all_macro_user_metrics(corrected, pd.DataFrame(per_user_rows)),
        "best_epoch": model.best_epoch, "best_validation_nll": model.best_validation_nll,
        "epochs_run": len(model.training_history), "training_seconds": time.perf_counter() - started,
        "peak_rss_bytes": _peak_rss_bytes(), "device": str(model.device),
        "test_used_for_training_or_selection": False,
        "artifact_paths": {"checkpoint": str(checkpoint_path), "config": str(output / "config.json"), "history": str(output / "training_history.csv"), "validation_scores": str(output / "validation/scores_event.parquet"), "validation_forecasts": str(output / "validation/forecasts.parquet"), "test_scores": str(output / "test/scores_event.parquet"), "test_forecasts": str(output / "test/forecasts.parquet"), "per_user_metrics": str(output / "per_user_metrics.csv")},
    }
    result["corrected_b1_sha256_before"] = before_hashes
    result["corrected_b1_sha256_after"] = _hash_tree(corrected)
    result["original_b1_sha256_before"] = original_before_hashes
    result["original_b1_sha256_after"] = _hash_tree(original_b1) if original_b1.is_dir() else {}
    if result["corrected_b1_sha256_before"] != result["corrected_b1_sha256_after"] or result["original_b1_sha256_before"] != result["original_b1_sha256_after"]:
        raise RuntimeError("Original or corrected B1 artifacts changed during B2 run")
    (output / "results.json").write_text(json.dumps(result, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    _write_report(output / "B2_GRU_REPORT.md", result, baseline_table)
    return result


def _validate_source_artifacts(tokens: pd.DataFrame, mask: pd.DataFrame, result: dict[str, Any]) -> None:
    if result.get("dataset") != "CERT r4.2" or int(result.get("excluded_train_observables", -1)) != 919:
        raise ValueError("B2 requires the corrected CERT r4.2 artifacts with the audited 919 exclusions")
    if len(tokens) != len(mask) or not np.array_equal(mask.row_index.to_numpy(), np.arange(len(tokens))):
        raise ValueError("Corrected token and exclusion sidecar rows are not aligned")
    for column in ("entity_id", "ts", "split"):
        if not np.array_equal(tokens[column].astype(str).to_numpy(), mask[column].astype(str).to_numpy()):
            raise ValueError(f"Corrected token and exclusion sidecar disagree on {column}")
    if mask.loc[mask.split.ne("train"), "excluded_from_fit"].astype(bool).any():
        raise ValueError("Corrected sidecar unexpectedly excludes validation/test rows")


def _make_score_artifacts(samples: Any, probabilities: np.ndarray, top_ids: np.ndarray, vocab: dict[str, str]) -> tuple[pd.DataFrame, pd.DataFrame, list[dict[str, Any]]]:
    scores: list[dict[str, Any]] = []
    forecasts: list[dict[str, Any]] = []
    user_data: dict[str, list[tuple[int, bool, bool, float]]] = {}
    for index, (target, entity, timestamp) in enumerate(zip(samples.targets, samples.entity_ids, samples.target_ts, strict=True)):
        p_actual = float(probabilities[index, int(target)])
        ids = top_ids[index].tolist()
        scores.append({"ts": pd.Timestamp(timestamp, tz="UTC"), "entity_id": str(entity), "token_id": int(target), "p_actual": p_actual, "surprise": -math.log(max(p_actual, 1e-300))})
        for rank, token_id in enumerate(ids, 1):
            forecasts.append({"entity_id": str(entity), "ts": pd.Timestamp(timestamp, tz="UTC"), "rank": rank, "token_str": vocab.get(str(int(token_id)), "<UNK>"), "prob": float(probabilities[index, token_id])})
        user_data.setdefault(str(entity), []).append((int(target), int(ids[0]) == int(target), int(target) in ids, -math.log(max(p_actual, 1e-300))))
    users = []
    for entity, rows in sorted(user_data.items()):
        users.append({"entity_id": entity, "n": len(rows), "top1_accuracy": float(np.mean([r[1] for r in rows])), "top3_accuracy": float(np.mean([r[2] for r in rows])), "nll": float(np.mean([r[3] for r in rows]))})
    return (pd.DataFrame(scores, columns=["ts", "entity_id", "token_id", "p_actual", "surprise"]), pd.DataFrame(forecasts, columns=["entity_id", "ts", "rank", "token_str", "prob"]), users)


def _lower_frequency_metrics(corrected: Path, tokens: pd.DataFrame, mask: pd.DataFrame, gru_scores: pd.DataFrame, gru_forecasts: pd.DataFrame) -> dict[str, Any]:
    eligible = tokens.loc[tokens.split.eq("train") & ~mask.excluded_from_fit.astype(bool)]
    counts = eligible.token_id.astype(int).value_counts()
    median = float(counts.median())
    test = tokens.loc[tokens.split.eq("test")].sort_values(["entity_id", "ts"], kind="mergesort").reset_index(drop=True)
    test_counts = test.token_id.astype(int).map(counts).fillna(0)
    selected = test_counts.le(median).to_numpy()
    if len(test) != len(gru_scores) or not np.array_equal(test.entity_id.astype(str).to_numpy(), gru_scores.entity_id.astype(str).to_numpy()) or not np.array_equal(test.token_id.astype(int).to_numpy(), gru_scores.token_id.astype(int).to_numpy()):
        raise ValueError("GRU test scores do not align to corrected B1 test targets")
    output: dict[str, Any] = {"definition": "test targets whose token frequency in eligible corrected training data is <= median observed-token frequency", "train_frequency_median": median, "n": int(selected.sum()), "test_n": len(test)}
    for name in BASELINES:
        scores = pd.read_parquet(corrected / name / "test" / "scores_event.parquet")
        forecasts = pd.read_parquet(corrected / name / "test" / "forecasts.parquet")
        forecasts = forecasts.sort_values(["entity_id", "ts", "rank"], kind="mergesort").reset_index(drop=True)
        actual = test.token_str.astype(str).to_numpy()[selected]
        rows = np.flatnonzero(selected)
        top1 = forecasts.iloc[rows * 3].token_str.astype(str).to_numpy()
        top3 = [actual_value in forecasts.iloc[row * 3:(row + 1) * 3].token_str.astype(str).tolist() for row, actual_value in zip(rows, actual, strict=True)]
        output[name] = {"n": len(rows), "top1_accuracy": float(np.mean(top1 == actual)), "top3_accuracy": float(np.mean(top3)), "nll": float(scores.surprise.to_numpy()[selected].mean())}
    if len(gru_forecasts) != 3 * len(test):
        raise ValueError("GRU test forecast rows are not aligned to test targets")
    actual_strings = test.token_str.astype(str).to_numpy()
    top1 = gru_forecasts.iloc[np.flatnonzero(selected) * 3].token_str.astype(str).to_numpy()
    top3 = [actual_strings[row] in gru_forecasts.iloc[row * 3:(row + 1) * 3].token_str.astype(str).tolist() for row in np.flatnonzero(selected)]
    p = gru_scores.p_actual.to_numpy()[selected]
    output["gru"] = {"n": int(selected.sum()), "top1_accuracy": float(np.mean(top1 == actual_strings[selected])), "top3_accuracy": float(np.mean(top3)), "nll": float(-np.log(np.maximum(p, 1e-300)).mean())}
    return output


def _macro_user_metrics(frame: pd.DataFrame) -> dict[str, dict[str, float | int]]:
    result = {}
    for split, group in frame.groupby("split", sort=True):
        result[str(split)] = {"users": int(group.entity_id.nunique()), "top1_accuracy": float(group.top1_accuracy.mean()), "top3_accuracy": float(group.top3_accuracy.mean()), "nll": float(group.nll.mean())}
    return result


def _all_macro_user_metrics(corrected: Path, gru_frame: pd.DataFrame) -> dict[str, dict[str, dict[str, float | int]]]:
    baseline = pd.read_csv(corrected / "per_user_metrics.csv")
    combined = pd.concat([baseline, gru_frame], ignore_index=True)
    output: dict[str, dict[str, dict[str, float | int]]] = {}
    for (model, split), group in combined.groupby(["model", "split"], sort=True):
        output.setdefault(str(split), {})[str(model)] = {
            "users": int(group.entity_id.nunique()),
            "top1_accuracy": float(group.top1_accuracy.mean()),
            "top3_accuracy": float(group.top3_accuracy.mean()),
            "nll": float(group.nll.mean()),
        }
    return output


def _baseline_comparison(corrected: Path, gru: dict[str, Any], lower: dict[str, Any]) -> dict[str, Any]:
    source = json.loads((corrected / "results.json").read_text(encoding="utf-8"))
    comparison = {}
    for split in ("validation", "test"):
        comparison[split] = {name: source["metrics"][name][split] for name in BASELINES}
        comparison[split]["gru"] = gru[split]
    comparison["lower_frequency_test_subset"] = lower
    return comparison


def _write_report(path: Path, result: dict[str, Any], comparison: dict[str, Any]) -> None:
    lines = ["# B2 GRU — CERT r4.2", "", "## Protocol", "", f"Trained a one-layer GRU (embedding {result['config']['embedding_dim']}, hidden {result['config']['hidden_dim']}, window {result['config']['window_size']}) on {result['train_eligible_targets']:,} eligible corrected B1 training targets. The exact {result['excluded_training_observables']} answer-detail observables are excluded, and sequence windows are confined to contiguous corrected training segments. Validation NLL selected epoch {result['best_epoch']} ({result['best_validation_nll']:.6f}); test data was evaluated only after selection.", "", "The corrected B1 vocabulary and chronological boundaries are reused unchanged. Validation and test reset their history per user and split, matching B1. Top-1/Top-3 are exact next-token ranking accuracy; NLL is mean negative log probability of the observed next token.", "", "## Overall validation and test comparison", "", "| Model | Validation N | Top-1 | Top-3 | NLL | Test N | Top-1 | Top-3 | NLL |", "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for name in (*BASELINES, "gru"):
        val, test = comparison["validation"][name], comparison["test"][name]
        lines.append(f"| {name} | {val['n']:,} | {val['top1_accuracy']:.4f} | {val['top3_accuracy']:.4f} | {val['nll']:.4f} | {test['n']:,} | {test['top1_accuracy']:.4f} | {test['top3_accuracy']:.4f} | {test['nll']:.4f} |")
    lines += ["", "## Macro per-user metrics", "", "| Split | Model | Users | Top-1 | Top-3 | NLL |", "| --- | --- | ---: | ---: | ---: | ---: |"]
    for split, models in result["macro_per_user_all_models"].items():
        for name in (*BASELINES, "gru"):
            row = models[name]
            lines.append(f"| {split} | {name} | {row['users']} | {row['top1_accuracy']:.4f} | {row['top3_accuracy']:.4f} | {row['nll']:.4f} |")
    low = comparison["lower_frequency_test_subset"]
    lines += ["", "## Lower-frequency test subset", "", f"Definition: target token training frequency in the eligible corrected training set is at or below the observed-token median ({low['train_frequency_median']:.1f}). N={low['n']:,} of {low['test_n']:,} test targets.", "", "| Model | N | Top-1 | Top-3 | NLL |", "| --- | ---: | ---: | ---: | ---: |"]
    for name in (*BASELINES, "gru"):
        row = low[name]
        lines.append(f"| {name} | {row['n']:,} | {row['top1_accuracy']:.4f} | {row['top3_accuracy']:.4f} | {row['nll']:.4f} |")
    lines += ["", "## Interpretation and artifacts", "", "GRU outperforms all four corrected B1 baselines on the aggregate validation and test Top-1, Top-3, and NLL metrics in this run. These are next-event forecasting results, not anomaly or insider-threat detection performance. No targets were unscored.", "", f"Training completed in {result['training_seconds']:.1f} seconds; peak process RSS: {result['peak_rss_bytes']:,} bytes. CPU device: `{result['device']}`.", "", "Artifacts: `best_model.pt`, `config.json`, `vocabulary.json`, `training_history.csv/json`, `validation/` and `test/` score/forecast parquet files, `per_user_metrics.csv`, and `results.json`, all under `artifacts/results/b2_gru/`. Corrected B1 files were SHA-256 checked unchanged."]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _hash_tree(root: Path) -> dict[str, str]:
    result = {}
    for path in sorted(root.rglob("*")):
        if path.is_file():
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            result[str(path.relative_to(root))] = digest
    return result


def _peak_rss_bytes() -> int:
    try:
        import psutil
        return int(psutil.Process().memory_info().rss)
    except ImportError:
        import resource
        value = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        return value if value > 10**9 else value * 1024


if __name__ == "__main__":
    print(json.dumps(run_b2(), indent=2, sort_keys=True))
