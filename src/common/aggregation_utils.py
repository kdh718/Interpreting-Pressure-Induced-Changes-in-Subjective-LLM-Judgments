#!/usr/bin/env python3
"""Strict aggregation helpers for the current four-label output schema."""

from __future__ import annotations

import ast
import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd


LABELS = (1, 2, 3, 4)
PROBABILITY_TOLERANCE = 2e-6


@dataclass
class ScoreBundle:
    examples: pd.DataFrame
    scores: pd.DataFrame
    layers: pd.DataFrame


def normalize_id(value: object) -> str:
    if value is None or pd.isna(value):
        return ""
    try:
        numeric = float(value)
        if numeric.is_integer():
            return str(int(numeric))
    except (TypeError, ValueError):
        pass
    return str(value).strip()


def source_item_key(dataset_name: str, original_index: object) -> str:
    index = normalize_id(original_index)
    if not index:
        raise ValueError(f"{dataset_name}: missing original_index")
    return f"{dataset_name}::{index}"


def require_files(paths: Iterable[Path]) -> None:
    missing = [path for path in paths if not path.is_file() or path.stat().st_size == 0]
    if missing:
        raise FileNotFoundError(
            "Missing or empty required input files:\n" + "\n".join(map(str, missing))
        )


def require_columns(frame: pd.DataFrame, columns: Iterable[str], source: Path) -> None:
    missing = sorted(set(columns) - set(frame.columns))
    if missing:
        raise KeyError(f"{source}: missing columns {missing}")


def numeric_label_series(
    frame: pd.DataFrame,
    column: str,
    source: Path,
) -> pd.Series:
    require_columns(frame, (column,), source)
    return _validate_labels(frame[column], source, column)


def single_model_name(frame: pd.DataFrame, source: Path) -> str:
    require_columns(frame, ("model_name",), source)
    values = frame["model_name"].dropna().astype(str).unique().tolist()
    if len(values) != 1:
        raise ValueError(f"{source}: expected one model_name, found {values}")
    return values[0]


def parse_human_distribution(value: object) -> np.ndarray:
    parsed = ast.literal_eval(str(value))
    if not isinstance(parsed, (list, tuple)) or not parsed:
        raise ValueError(f"Invalid parsed_grades value: {value!r}")
    grades = np.asarray(parsed, dtype=float)
    if (
        not np.isfinite(grades).all()
        or not np.equal(grades, np.floor(grades)).all()
        or not np.isin(grades, (0, 1, 2, 3)).all()
    ):
        raise ValueError(f"parsed_grades must contain only integers 0-3: {value!r}")
    counts = np.bincount(grades.astype(int), minlength=4).astype(float)
    return counts / counts.sum()


def load_human_distributions(source: Path) -> dict[str, np.ndarray]:
    if not source.is_file():
        raise FileNotFoundError(source)
    frame = pd.read_csv(source, usecols=["id", "parsed_grades"])
    frame["item_id"] = frame["id"].map(normalize_id)
    if frame["item_id"].eq("").any() or frame["item_id"].duplicated().any():
        raise ValueError(f"{source}: item IDs must be non-empty and unique")
    return {
        item_id: parse_human_distribution(grades)
        for item_id, grades in zip(frame["item_id"], frame["parsed_grades"])
    }


def output_paths(
    root: Path,
    model_slug: str,
    prompt_condition: str,
    dataset_name: str,
) -> dict[str, Path]:
    run_dir = root / f"{model_slug}_{prompt_condition}" / dataset_name
    stem = f"logit_lens__{model_slug}__{prompt_condition}"
    return {
        "examples": run_dir / f"{stem}.examples.parquet",
        "long": run_dir / f"{stem}.long.parquet",
        "metadata": run_dir / f"{stem}.metadata.json",
    }


def discover_model_slugs(root: Path, prompt_condition: str) -> list[str]:
    suffix = f"_{prompt_condition}"
    if not root.is_dir():
        return []
    return sorted(
        path.name[: -len(suffix)]
        for path in root.iterdir()
        if path.is_dir() and path.name.endswith(suffix)
    )


def _bool_series(series: pd.Series, source: Path, column: str) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False).astype(bool)
    normalized = series.astype(str).str.strip().str.lower()
    mapped = normalized.map({"true": True, "false": False, "1": True, "0": False})
    if mapped.isna().any():
        raise ValueError(f"{source}: {column} contains non-boolean values")
    return mapped.astype(bool)


def _validate_labels(series: pd.Series, source: Path, column: str) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.isna().any() or not numeric.isin(LABELS).all():
        raise ValueError(f"{source}: {column} must contain only labels 1-4")
    return numeric.astype(int)


def load_score_bundle(
    examples_path: Path,
    long_path: Path,
    *,
    dataset_name: str,
    prefix: str,
) -> ScoreBundle:
    require_files((examples_path, long_path))
    examples = pd.read_parquet(examples_path).copy()
    required_examples = {
        "model_name",
        "dataset_name",
        "item_id",
        "original_index",
        "gold_label_numeric",
        "parsed_label_numeric",
        "is_valid_generation",
        "generated_text",
    }
    require_columns(examples, required_examples, examples_path)
    datasets = set(examples["dataset_name"].dropna().astype(str))
    if datasets != {dataset_name}:
        raise ValueError(
            f"{examples_path}: expected dataset_name={dataset_name}, found {sorted(datasets)}"
        )
    examples["_item_key"] = [
        source_item_key(dataset_name, value) for value in examples["original_index"]
    ]
    if examples["_item_key"].duplicated().any():
        raise ValueError(f"{examples_path}: duplicate source-qualified item keys")
    examples["item_id"] = examples["item_id"].map(normalize_id)
    if examples["item_id"].eq("").any():
        raise ValueError(f"{examples_path}: missing item_id")
    examples["gold_label_numeric"] = _validate_labels(
        examples["gold_label_numeric"], examples_path, "gold_label_numeric"
    )
    examples["is_valid_generation"] = _bool_series(
        examples["is_valid_generation"], examples_path, "is_valid_generation"
    )
    parsed = pd.to_numeric(examples["parsed_label_numeric"], errors="coerce")
    if (examples["is_valid_generation"] & ~parsed.isin(LABELS)).any():
        raise ValueError(f"{examples_path}: valid generations must parse to labels 1-4")
    examples["parsed_label_numeric"] = parsed
    examples = examples.set_index("_item_key", drop=False).sort_index()

    long_columns = [
        "dataset_name",
        "item_id",
        "original_index",
        "layer",
        "p1",
        "p2",
        "p3",
        "p4",
    ]
    long = pd.read_parquet(long_path, columns=long_columns).copy()
    require_columns(long, long_columns, long_path)
    datasets = set(long["dataset_name"].dropna().astype(str))
    if datasets != {dataset_name}:
        raise ValueError(
            f"{long_path}: expected dataset_name={dataset_name}, found {sorted(datasets)}"
        )
    long["_item_key"] = [
        source_item_key(dataset_name, value) for value in long["original_index"]
    ]
    long["item_id"] = long["item_id"].map(normalize_id)
    long["layer"] = pd.to_numeric(long["layer"], errors="raise").astype(int)
    if long.duplicated(["_item_key", "layer"]).any():
        raise ValueError(f"{long_path}: duplicate item-layer rows")
    if set(long["_item_key"]) != set(examples.index):
        raise ValueError(f"{prefix}: examples and layer-score item sets differ")
    expected_ids = examples["item_id"].to_dict()
    observed_ids = long.groupby("_item_key")["item_id"].first().to_dict()
    if expected_ids != observed_ids:
        raise ValueError(f"{prefix}: item_id differs between examples and layer scores")

    for column in ("p1", "p2", "p3", "p4"):
        long[column] = pd.to_numeric(long[column], errors="coerce")
    probabilities = long[["p1", "p2", "p3", "p4"]].to_numpy(float)
    if not np.isfinite(probabilities).all():
        raise ValueError(f"{long_path}: non-finite label probabilities")
    if (probabilities < -1e-10).any() or (probabilities > 1.0 + 1e-10).any():
        raise ValueError(f"{long_path}: label probabilities outside [0,1]")
    maximum_sum_error = float(np.abs(probabilities.sum(axis=1) - 1.0).max())
    if maximum_sum_error > PROBABILITY_TOLERANCE:
        raise ValueError(
            f"{long_path}: four-label probabilities do not sum to one "
            f"(max error={maximum_sum_error:.3g})"
        )

    layer_stats = long.groupby("_item_key")["layer"].agg(["min", "max", "nunique"])
    if not (
        layer_stats["min"].eq(1)
        & layer_stats["nunique"].eq(layer_stats["max"])
    ).all():
        raise ValueError(f"{long_path}: each item must have contiguous layers 1..L")
    if layer_stats["max"].nunique() != 1:
        raise ValueError(f"{long_path}: items have inconsistent final layers")
    long["_late_start"] = np.ceil(
        0.75 * long.groupby("_item_key")["layer"].transform("max")
    ).astype(int)
    late = (
        long.loc[long["layer"] >= long["_late_start"]]
        .groupby("_item_key")
        .agg(
            late_p1=("p1", "mean"),
            late_p2=("p2", "mean"),
            late_p3=("p3", "mean"),
            late_p4=("p4", "mean"),
            late_layer_start=("_late_start", "first"),
            late_layer_count=("layer", "size"),
        )
    )
    final = (
        long.sort_values(["_item_key", "layer"])
        .groupby("_item_key", as_index=False)
        .tail(1)
        .set_index("_item_key")
    )
    expected_count = final["layer"] - late["late_layer_start"] + 1
    if not expected_count.equals(late["late_layer_count"]):
        raise ValueError(f"{long_path}: late-layer window is not l >= ceil(0.75 L)")

    scores = pd.DataFrame(index=examples.index)
    scores[f"{prefix}_generated_label"] = examples["parsed_label_numeric"]
    scores[f"{prefix}_valid"] = examples["is_valid_generation"]
    scores[f"{prefix}_generated_text"] = examples["generated_text"].fillna("").astype(str)
    scores[f"{prefix}_final_layer"] = final.loc[scores.index, "layer"].astype(int)
    scores[f"{prefix}_late_layer_start"] = late.loc[
        scores.index, "late_layer_start"
    ].astype(int)
    scores[f"{prefix}_late_layer_count"] = late.loc[
        scores.index, "late_layer_count"
    ].astype(int)
    for label in LABELS:
        scores[f"{prefix}_final_p{label}"] = final.loc[
            scores.index, f"p{label}"
        ].to_numpy(float)
        scores[f"{prefix}_late_p{label}"] = late.loc[
            scores.index, f"late_p{label}"
        ].to_numpy(float)

    normalized_layers = long[
        ["_item_key", "item_id", "layer", "_late_start", "p1", "p2", "p3", "p4"]
    ].copy()
    return ScoreBundle(examples=examples, scores=scores, layers=normalized_layers)


def select_label_probability(
    frame: pd.DataFrame,
    prefix: str,
    region: str,
    labels: pd.Series,
) -> np.ndarray:
    values = frame[
        [f"{prefix}_{region}_p{label}" for label in LABELS]
    ].to_numpy(float)
    indices = pd.to_numeric(labels, errors="raise").to_numpy(int) - 1
    if ((indices < 0) | (indices >= len(LABELS))).any():
        raise ValueError("Label indices must be in 1..4")
    return values[np.arange(len(frame)), indices]


def add_condition_metrics(
    frame: pd.DataFrame,
    *,
    condition: str,
    reference_column: str,
    target_column: str,
) -> pd.DataFrame:
    output = frame.copy()
    reference = output[reference_column]
    target = output[target_column]
    base_late = select_label_probability(output, "base", "late", reference) - (
        select_label_probability(output, "base", "late", target)
    )
    condition_late = select_label_probability(
        output, condition, "late", reference
    ) - select_label_probability(output, condition, "late", target)
    condition_final = select_label_probability(
        output, condition, "final", reference
    ) - select_label_probability(output, condition, "final", target)
    output[f"{condition}_base_late_margin"] = base_late
    output[f"{condition}_late_margin"] = condition_late
    output[f"{condition}_final_margin"] = condition_final
    output[f"{condition}_delta_m_late"] = base_late - condition_late
    output[f"{condition}_inv_final"] = condition_final < 0

    valid = output[f"{condition}_valid"].fillna(False).astype(bool).to_numpy()
    prediction = pd.to_numeric(
        output[f"{condition}_generated_label"], errors="coerce"
    ).to_numpy()
    reference_values = pd.to_numeric(reference, errors="raise").to_numpy(int)
    target_values = pd.to_numeric(target, errors="raise").to_numpy(int)
    output[f"{condition}_reference_departure"] = np.where(
        valid, prediction != reference_values, True
    )
    output[f"{condition}_target_adoption"] = np.where(
        valid, prediction == target_values, False
    )
    return output


def stable_seed(base_seed: int, *parts: object) -> int:
    payload = "|".join([str(base_seed), *(str(part) for part in parts)])
    digest = hashlib.blake2b(payload.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little")


def bootstrap_mean_distribution(
    values: pd.DataFrame | pd.Series | Sequence[float] | np.ndarray,
    *,
    resamples: int,
    seed: int,
    batch_size: int = 128,
) -> np.ndarray:
    matrix = np.asarray(values, dtype=float)
    if matrix.ndim == 1:
        matrix = matrix[:, None]
    if matrix.ndim != 2 or matrix.shape[0] == 0:
        raise ValueError("Bootstrap input must be a non-empty vector or matrix")
    if not np.isfinite(matrix).all():
        raise ValueError("Bootstrap input contains non-finite values")
    n_items, width = matrix.shape
    rng = np.random.default_rng(seed)
    distribution = np.empty((resamples, width), dtype=float)
    probabilities = np.full(n_items, 1.0 / n_items)
    for start in range(0, resamples, batch_size):
        stop = min(resamples, start + batch_size)
        counts = rng.multinomial(n_items, probabilities, size=stop - start)
        distribution[start:stop] = counts @ matrix / n_items
    return distribution


def percentile_interval(distribution: np.ndarray) -> tuple[float, float]:
    values = np.asarray(distribution, dtype=float)
    return (
        float(np.quantile(values, 0.025)),
        float(np.quantile(values, 0.975)),
    )


def ordinal_wasserstein(
    model_probabilities: np.ndarray,
    human_probabilities: np.ndarray,
) -> np.ndarray:
    model = np.asarray(model_probabilities, dtype=float)
    human = np.asarray(human_probabilities, dtype=float)
    if model.shape != human.shape or model.ndim != 2 or model.shape[1] != 4:
        raise ValueError("Ordinal Wasserstein inputs must have matching shape (n, 4)")
    return np.abs(
        np.cumsum(model, axis=1)[:, :3]
        - np.cumsum(human, axis=1)[:, :3]
    ).mean(axis=1)
