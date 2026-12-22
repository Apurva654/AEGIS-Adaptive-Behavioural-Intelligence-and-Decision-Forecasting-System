"""Small CPU-capable GRU sequence model for B2 next-event forecasting."""

from __future__ import annotations

import copy
import random
from dataclasses import asdict, dataclass
from typing import Any, Sequence

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from aegis.core.interfaces import SequenceModel


@dataclass(frozen=True)
class GRUConfig:
    embedding_dim: int = 32
    hidden_dim: int = 64
    num_layers: int = 1
    window_size: int = 20
    batch_size: int = 256
    learning_rate: float = 0.001
    weight_decay: float = 0.0
    max_epochs: int = 30
    patience: int = 4
    min_delta: float = 1e-4
    seed: int = 17
    num_threads: int = 4
    device: str = "cpu"


@dataclass(frozen=True)
class SequenceSamples:
    inputs: np.ndarray
    targets: np.ndarray
    entity_ids: np.ndarray
    target_ts: np.ndarray
    token_row_indices: np.ndarray
    split: str


def seed_everything(seed: int, num_threads: int = 4) -> None:
    """Set deterministic Python, NumPy, and PyTorch CPU random state."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(max(1, int(num_threads)))
    torch.use_deterministic_algorithms(True)


class GRUSequenceModel(nn.Module, SequenceModel):
    """One-layer GRU with masked left padding and a vocabulary-sized output."""

    def __init__(self, vocab_size: int, config: GRUConfig | None = None) -> None:
        nn.Module.__init__(self)
        if vocab_size < 2:
            raise ValueError("vocab_size must be at least 2")
        self.config = config or GRUConfig()
        if self.config.num_layers != 1:
            raise ValueError("B2 uses exactly one GRU layer")
        self.vocab_size = int(vocab_size)
        self.pad_id = self.vocab_size
        self.device = torch.device(self.config.device)
        self.embedding = nn.Embedding(
            num_embeddings=self.vocab_size + 1,
            embedding_dim=self.config.embedding_dim,
            padding_idx=self.pad_id,
        )
        self.gru = nn.GRU(
            input_size=self.config.embedding_dim,
            hidden_size=self.config.hidden_dim,
            num_layers=1,
            batch_first=True,
        )
        self.output = nn.Linear(self.config.hidden_dim, self.vocab_size)
        self.to(self.device)
        self.training_history: list[dict[str, float | int]] = []
        self.best_epoch: int | None = None
        self.best_validation_nll: float | None = None

    def forward(self, histories: torch.Tensor) -> torch.Tensor:
        """Return next-token logits for `(batch, history_window)` integer input."""
        if histories.ndim != 2 or histories.shape[1] != self.config.window_size:
            raise ValueError(f"histories must have shape (batch, {self.config.window_size})")
        embedded = self.embedding(histories.to(self.device))
        _sequence, hidden = self.gru(embedded)
        return self.output(hidden[-1])

    def predict_next(self, sequence: Sequence[int]) -> dict[int, float]:
        """Predict the next token from the most recent fixed-width history."""
        history = [int(token) for token in sequence[-self.config.window_size:]]
        if any(token < 0 or token >= self.vocab_size for token in history):
            raise ValueError("sequence contains token IDs outside the configured vocabulary")
        padded = _pad_history(history, self.config.window_size, self.pad_id)
        self.eval()
        with torch.no_grad():
            probabilities = torch.softmax(self(torch.as_tensor([padded], dtype=torch.long)), dim=-1)[0]
        return {token_id: float(probabilities[token_id].item()) for token_id in range(self.vocab_size)}

    def fit(
        self,
        tokens: Any,
        validation_tokens: Any | None = None,
        config: GRUConfig | None = None,
    ) -> None:
        """Fit from prepared training/validation sequences; accepts no test data."""
        if not isinstance(tokens, SequenceSamples) or not isinstance(validation_tokens, SequenceSamples):
            raise TypeError("GRU fit requires training and validation SequenceSamples")
        if tokens.split != "train" or validation_tokens.split != "validation":
            raise ValueError("GRU fit accepts only train samples and validation samples")
        self.fit_samples(tokens, validation_tokens, config or self.config)

    def fit_samples(self, train: SequenceSamples, validation: SequenceSamples, config: GRUConfig) -> None:
        """Optimize cross-entropy and retain the checkpoint with best validation NLL."""
        if train.split != "train" or validation.split != "validation":
            raise ValueError("Training/validation split labels are invalid")
        if len(train.targets) == 0 or len(validation.targets) == 0:
            raise ValueError("Training and validation samples must be non-empty")
        seed_everything(config.seed, config.num_threads)
        # Re-seed after model construction as well as the loader to make the training
        # order reproducible. Weights are initialized by the runner after seeding.
        generator = torch.Generator(device="cpu").manual_seed(config.seed)
        dataset = TensorDataset(torch.from_numpy(train.inputs), torch.from_numpy(train.targets))
        loader = DataLoader(dataset, batch_size=config.batch_size, shuffle=True, generator=generator, num_workers=0)
        optimizer = torch.optim.AdamW(self.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
        criterion = nn.CrossEntropyLoss()
        best_state: dict[str, torch.Tensor] | None = None
        best_nll = float("inf")
        best_epoch: int | None = None
        stale_epochs = 0
        history: list[dict[str, float | int]] = []
        for epoch in range(1, config.max_epochs + 1):
            self.train()
            train_loss_sum = 0.0
            train_n = 0
            for batch_inputs, batch_targets in loader:
                batch_inputs = batch_inputs.to(self.device)
                batch_targets = batch_targets.to(self.device)
                optimizer.zero_grad(set_to_none=True)
                logits = self(batch_inputs)
                loss = criterion(logits, batch_targets)
                loss.backward()
                optimizer.step()
                train_loss_sum += float(loss.detach().item()) * len(batch_targets)
                train_n += len(batch_targets)
            train_nll = train_loss_sum / train_n
            validation_nll = self._nll(validation)
            history.append({"epoch": epoch, "train_nll": train_nll, "validation_nll": validation_nll})
            if validation_nll < best_nll - config.min_delta:
                best_nll = validation_nll
                best_epoch = epoch
                best_state = copy.deepcopy(self.state_dict())
                stale_epochs = 0
            else:
                stale_epochs += 1
            if stale_epochs >= config.patience:
                break
        if best_state is None or best_epoch is None:
            raise RuntimeError("GRU training did not produce a validation checkpoint")
        self.load_state_dict(best_state)
        self.training_history = history
        self.best_epoch = best_epoch
        self.best_validation_nll = best_nll

    def _nll(self, samples: SequenceSamples) -> float:
        self.eval()
        total = 0.0
        n = 0
        with torch.no_grad():
            for start in range(0, len(samples.targets), self.config.batch_size):
                end = start + self.config.batch_size
                inputs = torch.from_numpy(samples.inputs[start:end]).to(self.device)
                targets = torch.from_numpy(samples.targets[start:end]).to(self.device)
                logits = self(inputs)
                total += float(nn.functional.cross_entropy(logits, targets, reduction="sum").item())
                n += len(targets)
        return total / n


def _pad_history(history: Sequence[int], window_size: int, pad_id: int) -> list[int]:
    values = [int(value) for value in history[-window_size:]]
    return [pad_id] * (window_size - len(values)) + values


def build_training_samples(
    tokens: pd.DataFrame,
    exclusion_mask: pd.DataFrame,
    vocab_size: int,
    window_size: int = 20,
) -> SequenceSamples:
    """Build padded train examples only inside eligible corrected B1 segments."""
    _validate_token_sidecar_alignment(tokens, exclusion_mask)
    if vocab_size <= 0:
        raise ValueError("vocab_size must be positive")
    excluded = exclusion_mask["excluded_from_fit"].astype(bool).to_numpy()
    segment_ids = exclusion_mask["train_segment_id"].astype(int).to_numpy()
    positional = tokens.reset_index(drop=True)
    rows = positional.loc[positional["split"].eq("train")].copy()
    rows["_row_index"] = rows.index.to_numpy()
    rows = rows.loc[~excluded[rows["_row_index"].to_numpy()]]
    rows["_segment"] = segment_ids[rows["_row_index"].to_numpy()]
    return _build_grouped_samples(rows, "train", vocab_size, window_size, ["entity_id", "_segment"])


def build_evaluation_samples(
    tokens: pd.DataFrame,
    split: str,
    vocab_size: int,
    window_size: int = 20,
) -> SequenceSamples:
    """Build every held-out target, using only preceding rows within each entity/split."""
    if split not in {"validation", "test"}:
        raise ValueError("evaluation split must be validation or test")
    positional = tokens.reset_index(drop=True)
    rows = positional.loc[positional["split"].eq(split)].copy()
    rows["_row_index"] = rows.index.to_numpy()
    return _build_grouped_samples(rows, split, vocab_size, window_size, ["entity_id"])


def _build_grouped_samples(
    rows: pd.DataFrame,
    split: str,
    vocab_size: int,
    window_size: int,
    group_columns: list[str],
) -> SequenceSamples:
    ordered = rows.sort_values(["entity_id", "ts"], kind="mergesort")
    inputs: list[list[int]] = []
    targets: list[int] = []
    entities: list[str] = []
    timestamps: list[np.datetime64] = []
    row_indices: list[int] = []
    for _key, group in ordered.groupby(group_columns, sort=True):
        values = group["token_id"].astype(int).tolist()
        times = pd.to_datetime(group["ts"], utc=True).tolist()
        indexes = group["_row_index"].astype(int).tolist()
        entity = str(group["entity_id"].iloc[0])
        for target_index, target in enumerate(values):
            if target < 0 or target >= vocab_size:
                raise ValueError(f"Target token ID {target} is outside vocabulary size {vocab_size}")
            history = values[max(0, target_index - window_size):target_index]
            inputs.append(_pad_history(history, window_size, vocab_size))
            targets.append(target)
            entities.append(entity)
            timestamps.append(times[target_index].to_datetime64())
            row_indices.append(indexes[target_index])
    input_array = np.asarray(inputs, dtype=np.int64)
    if input_array.size == 0:
        input_array = np.empty((0, window_size), dtype=np.int64)
    return SequenceSamples(
        inputs=input_array.reshape((-1, window_size)),
        targets=np.asarray(targets, dtype=np.int64),
        entity_ids=np.asarray(entities, dtype=str),
        target_ts=np.asarray(timestamps, dtype="datetime64[ns]"),
        token_row_indices=np.asarray(row_indices, dtype=np.int64),
        split=split,
    )


def _validate_token_sidecar_alignment(tokens: pd.DataFrame, exclusion_mask: pd.DataFrame) -> None:
    required = {"ts", "entity_id", "token_id", "split"}
    if missing := required - set(tokens.columns):
        raise ValueError(f"tokens missing columns: {sorted(missing)}")
    sidecar_required = {"row_index", "entity_id", "ts", "split", "excluded_from_fit", "train_segment_id"}
    if missing := sidecar_required - set(exclusion_mask.columns):
        raise ValueError(f"exclusion sidecar missing columns: {sorted(missing)}")
    if len(tokens) != len(exclusion_mask) or not np.array_equal(exclusion_mask.row_index.to_numpy(), np.arange(len(tokens))):
        raise ValueError("token and exclusion sidecar rows are not aligned")
    if not np.array_equal(tokens.entity_id.astype(str).to_numpy(), exclusion_mask.entity_id.astype(str).to_numpy()):
        raise ValueError("token and exclusion sidecar entities differ")
    if not np.array_equal(pd.to_datetime(tokens.ts, utc=True).to_numpy(), pd.to_datetime(exclusion_mask.ts, utc=True).to_numpy()):
        raise ValueError("token and exclusion sidecar timestamps differ")
    if not np.array_equal(tokens.split.astype(str).to_numpy(), exclusion_mask.split.astype(str).to_numpy()):
        raise ValueError("token and exclusion sidecar splits differ")


def calculate_metrics(probabilities: np.ndarray, targets: np.ndarray) -> dict[str, float | int]:
    """Calculate B1-compatible Top-1, Top-3, and mean NLL from probabilities."""
    probs = np.asarray(probabilities, dtype=np.float64)
    actual = np.asarray(targets, dtype=np.int64)
    if probs.ndim != 2 or probs.shape[0] != len(actual) or len(actual) == 0:
        raise ValueError("probabilities must be (n, vocab) and targets must be non-empty")
    if np.any(actual < 0) or np.any(actual >= probs.shape[1]):
        raise ValueError("target token IDs are outside the probability vocabulary")
    top = np.argsort(-probs, axis=1, kind="stable")[:, :min(3, probs.shape[1])]
    actual_p = probs[np.arange(len(actual)), actual]
    return {
        "n": int(len(actual)),
        "top1_accuracy": float(np.mean(top[:, 0] == actual)),
        "top3_accuracy": float(np.mean(np.any(top == actual[:, None], axis=1))),
        "nll": float(np.mean(-np.log(np.maximum(actual_p, 1e-300)))),
    }


def predict_samples(model: GRUSequenceModel, samples: SequenceSamples, batch_size: int) -> tuple[np.ndarray, np.ndarray]:
    """Return probabilities and argmax IDs for a pre-built split, with no fitting."""
    model.eval()
    output: list[np.ndarray] = []
    predicted: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(samples.targets), batch_size):
            inputs = torch.from_numpy(samples.inputs[start:start + batch_size]).to(model.device)
            probs = torch.softmax(model(inputs), dim=-1).cpu().numpy()
            output.append(probs)
            predicted.append(np.argsort(-probs, axis=1, kind="stable")[:, :min(3, model.vocab_size)])
    return np.concatenate(output, axis=0), np.concatenate(predicted, axis=0)
