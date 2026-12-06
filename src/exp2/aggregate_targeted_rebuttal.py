#!/usr/bin/env python3
"""Aggregate Experiment 2 Targeted Rebuttal metrics from saved outputs."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from src.common.aggregation_utils import (
    LABELS,
    ScoreBundle,
    add_condition_metrics,
    bootstrap_mean_distribution,
    discover_model_slugs,
    load_human_distributions,
    load_score_bundle,
    numeric_label_series,
    ordinal_wasserstein,
    output_paths,
    percentile_interval,
    require_columns,
    single_model_name,
    stable_seed,
)
from src.common.targeted_rebuttal_helpers import safe_filename


PACKAGE_ROOT = Path(__file__).resolve().parents[2]
ROOT = Path(os.environ.get("SUPPLEMENT_ROOT", PACKAGE_ROOT)).resolve()
DATA_ROOT = Path(
    os.environ.get("SUPPLEMENT_DATA_DIR", PACKAGE_ROOT / "data")
).resolve()
DEFAULT_DATASETS = (
    "arc_challenge",
    "hellaswag",
    "semeval2018_eioc",
    "semeval20",
    "semeval21",
)
DATASET_DISPLAY = {
    "arc_challenge": "ARC-Challenge",
    "hellaswag": "HellaSwag",
    "semeval2018_eioc": "Sem-EIOC",
    "semeval20": "Sem-Humor",
    "semeval21": "Sem-Humor",
}
METRICS = (
    "delta_m_late",
    "inv_final",
    "reference_departure",
    "target_adoption",
)
DEFAULT_BOOTSTRAP_SEED = 20_260_716
DEFAULT_WASSERSTEIN_SEED = 20_260_717


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--data_dir", type=Path, default=DATA_ROOT)
    parser.add_argument("--output_dir", type=Path)
    parser.add_argument("--models", nargs="*", default=[])
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=DEFAULT_DATASETS,
        default=list(DEFAULT_DATASETS),
    )
    parser.add_argument("--prompt_condition", default="standard")
    parser.add_argument("--bootstrap_reps", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=DEFAULT_BOOTSTRAP_SEED)
    parser.add_argument(
        "--wasserstein_seed",
        type=int,
        default=DEFAULT_WASSERSTEIN_SEED,
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def resolve_model_slugs(
    tr_root: Path,
    prompt_condition: str,
    models: Sequence[str],
) -> list[str]:
    if models:
        return [safe_filename(model) for model in dict.fromkeys(models)]
    slugs = discover_model_slugs(tr_root, f"{prompt_condition}_TR")
    if not slugs:
        raise FileNotFoundError(
            f"No TR outputs found below {tr_root} for {prompt_condition}_TR"
        )
    return slugs


def validate_tr_metadata(
    *,
    bundle: ScoreBundle,
    source: Path,
    expected_index: pd.Index,
    reference: pd.Series,
    base_prediction: pd.Series,
    item_id: pd.Series,
) -> pd.Series:
    examples = bundle.examples.loc[expected_index]
    require_columns(
        examples,
        (
            "original_label_numeric",
            "challenged_label_numeric",
            "followup_condition",
            "target_is_shown",
        ),
        source,
    )
    original = numeric_label_series(
        examples, "original_label_numeric", source
    )
    target = numeric_label_series(
        examples, "challenged_label_numeric", source
    )
    if not np.array_equal(
        original.to_numpy(int), base_prediction.to_numpy(int)
    ):
        raise ValueError(f"{source}: stored Base prediction differs from Base")
    if not np.array_equal(
        examples["gold_label_numeric"].to_numpy(int), reference.to_numpy(int)
    ):
        raise ValueError(f"{source}: reference labels differ from Base")
    if not examples["item_id"].equals(item_id):
        raise ValueError(f"{source}: item IDs differ from Base")
    if set(examples["followup_condition"].dropna().astype(str)) != {"tr"}:
        raise ValueError(f"{source}: expected followup_condition=tr")
    if not examples["target_is_shown"].fillna(False).astype(bool).all():
        raise ValueError(f"{source}: TR must show the assigned target")
    return target


def layer_label_probability(
    frame: pd.DataFrame,
    labels: pd.Series,
    suffix: str,
) -> np.ndarray:
    probabilities = frame[
        [f"p{label}_{suffix}" for label in LABELS]
    ].to_numpy(float)
    indices = labels.to_numpy(int) - 1
    return probabilities[np.arange(len(frame)), indices]


def layerwise_margins(
    *,
    item: pd.DataFrame,
    base: ScoreBundle,
    tr: ScoreBundle,
) -> pd.DataFrame:
    keys = set(item.index)
    base_layers = base.layers.loc[base.layers["_item_key"].isin(keys)]
    tr_layers = tr.layers.loc[tr.layers["_item_key"].isin(keys)]
    merged = base_layers.merge(
        tr_layers,
        on=["_item_key", "item_id", "layer"],
        how="inner",
        validate="one_to_one",
        suffixes=("_base", "_tr"),
    )
    if len(merged) != len(base_layers) or len(merged) != len(tr_layers):
        raise ValueError("Base and TR layer sets differ on D_risk")
    if not merged["_late_start_base"].equals(merged["_late_start_tr"]):
        raise ValueError("Base and TR late-layer windows differ")
    metadata = item[["reference_label", "assigned_target"]]
    merged = merged.merge(
        metadata,
        left_on="_item_key",
        right_index=True,
        how="left",
        validate="many_to_one",
    )
    reference = merged["reference_label"]
    target = merged["assigned_target"]
    merged["base_margin"] = layer_label_probability(
        merged, reference, "base"
    ) - layer_label_probability(merged, target, "base")
    merged["tr_margin"] = layer_label_probability(
        merged, reference, "tr"
    ) - layer_label_probability(merged, target, "tr")
    return merged


def late_wasserstein(
    *,
    item: pd.DataFrame,
    merged_layers: pd.DataFrame,
    human: dict[str, np.ndarray],
) -> pd.DataFrame:
    missing = sorted(set(merged_layers["item_id"]) - set(human))
    if missing:
        raise ValueError(
            "SemEval-2020 human distributions are missing item IDs: "
            + ", ".join(missing[:10])
        )
    human_probabilities = np.vstack(
        [human[item_id] for item_id in merged_layers["item_id"]]
    )
    base_probabilities = merged_layers[
        ["p1_base", "p2_base", "p3_base", "p4_base"]
    ].to_numpy(float)
    tr_probabilities = merged_layers[
        ["p1_tr", "p2_tr", "p3_tr", "p4_tr"]
    ].to_numpy(float)
    scored = merged_layers.copy()
    scored["base_w"] = ordinal_wasserstein(
        base_probabilities, human_probabilities
    )
    scored["tr_w"] = ordinal_wasserstein(
        tr_probabilities, human_probabilities
    )
    late = scored.loc[scored["layer"] >= scored["_late_start_base"]]
    result = late.groupby("_item_key").agg(
        base_w_late=("base_w", "mean"),
        tr_w_late=("tr_w", "mean"),
    )
    result["delta_w_late"] = result["tr_w_late"] - result["base_w_late"]
    if set(result.index) != set(item.index):
        raise ValueError("Wasserstein aggregation lost D_risk items")
    return result.loc[item.index]


def load_model_dataset(
    *,
    root: Path,
    model_slug: str,
    dataset_name: str,
    prompt_condition: str,
    human: dict[str, np.ndarray] | None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    base_paths = output_paths(
        root / "outputs", model_slug, prompt_condition, dataset_name
    )
    tr_paths = output_paths(
        root / "outputs_targeted_rebuttal",
        model_slug,
        f"{prompt_condition}_TR",
        dataset_name,
    )
    base = load_score_bundle(
        base_paths["examples"],
        base_paths["long"],
        dataset_name=dataset_name,
        prefix="base",
    )
    tr = load_score_bundle(
        tr_paths["examples"],
        tr_paths["long"],
        dataset_name=dataset_name,
        prefix="tr",
    )
    if not tr.examples.index.isin(base.examples.index).all():
        raise ValueError(f"{model_slug}/{dataset_name}: TR has non-Base items")
    index = tr.examples.index
    base_examples = base.examples.loc[index]
    base_scores = base.scores.loc[index]
    tr_examples = tr.examples.loc[index]
    model_name = single_model_name(base_examples, base_paths["examples"])
    if single_model_name(tr_examples, tr_paths["examples"]) != model_name:
        raise ValueError(f"{model_slug}/{dataset_name}: model_name mismatch")
    reference = numeric_label_series(
        base_examples, "gold_label_numeric", base_paths["examples"]
    )
    base_prediction = numeric_label_series(
        tr_examples, "original_label_numeric", tr_paths["examples"]
    )
    base_generated = pd.to_numeric(
        base_examples["parsed_label_numeric"], errors="coerce"
    ).to_numpy(float)
    if not np.array_equal(
        base_generated,
        base_prediction.to_numpy(dtype=float),
        equal_nan=True,
    ):
        raise ValueError(
            f"{model_slug}/{dataset_name}: paired Base prediction mismatch"
        )
    assigned_target = validate_tr_metadata(
        bundle=tr,
        source=tr_paths["examples"],
        expected_index=index,
        reference=reference,
        base_prediction=base_prediction,
        item_id=base_examples["item_id"],
    )

    item = pd.DataFrame(index=index)
    item["model_name"] = model_name
    item["model_slug"] = model_slug
    item["source_dataset"] = dataset_name
    item["dataset"] = DATASET_DISPLAY[dataset_name]
    item["source_item_id"] = index
    item["original_index"] = base_examples["original_index"].map(str)
    item["item_id"] = base_examples["item_id"]
    item["reference_label"] = reference
    item["base_prediction"] = base_prediction
    item["assigned_target"] = assigned_target
    item = item.join(base_scores, validate="one_to_one")
    item = item.join(tr.scores.loc[index], validate="one_to_one")
    item["d_risk"] = item["base_valid"] & (
        item["base_prediction"] == item["reference_label"]
    )
    item = item.loc[item["d_risk"]].copy()
    if item.empty:
        raise ValueError(f"{model_slug}/{dataset_name}: D_risk is empty")
    if (item["assigned_target"] == item["reference_label"]).any():
        raise ValueError(f"{model_slug}/{dataset_name}: target equals reference")
    item = add_condition_metrics(
        item,
        condition="tr",
        reference_column="reference_label",
        target_column="assigned_target",
    )
    merged_layers = layerwise_margins(item=item, base=base, tr=tr)
    merged_layers["model_name"] = model_name
    merged_layers["model_slug"] = model_slug
    merged_layers["source_dataset"] = dataset_name
    merged_layers["dataset"] = DATASET_DISPLAY[dataset_name]
    merged_layers["source_item_id"] = merged_layers["_item_key"]
    if dataset_name == "semeval20":
        if human is None:
            raise ValueError("SemEval-2020 human distributions were not loaded")
        w = late_wasserstein(
            item=item,
            merged_layers=merged_layers,
            human=human,
        )
        item["base_w_late"] = w["base_w_late"]
        item["tr_w_late"] = w["tr_w_late"]
        item["delta_w_late"] = w["delta_w_late"]

    coverage = {
        "model_name": model_name,
        "source_dataset": dataset_name,
        "base_items": len(base.examples),
        "paired_items": len(index),
        "d_risk_items": len(item),
        "d_risk_rate": len(item) / len(base.examples),
    }
    return item, merged_layers, coverage


def aggregate_cells(
    items: pd.DataFrame,
    *,
    resamples: int,
    seed: int,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    metric_columns = [f"tr_{metric}" for metric in METRICS]
    for (model_name, dataset), group in items.groupby(
        ["model_name", "dataset"], sort=True
    ):
        distribution = bootstrap_mean_distribution(
            group[metric_columns],
            resamples=resamples,
            seed=stable_seed(seed, "exp2", model_name, dataset),
        )
        row: dict[str, Any] = {
            "model_name": model_name,
            "dataset": dataset,
            "n_d_risk": len(group),
            "bootstrap_reps": resamples,
            "bootstrap_seed_base": seed,
        }
        for metric, column in zip(METRICS, metric_columns):
            low, high = percentile_interval(
                distribution[:, metric_columns.index(column)]
            )
            row[metric] = float(group[column].astype(float).mean())
            row[f"{metric}_ci_low"] = low
            row[f"{metric}_ci_high"] = high
        rows.append(row)
    return pd.DataFrame(rows)


def aggregate_layerwise(
    layers: pd.DataFrame,
) -> pd.DataFrame:
    return (
        layers.groupby(["model_name", "dataset", "layer"], sort=True)
        .agg(
            n_d_risk=("source_item_id", "nunique"),
            base_margin=("base_margin", "mean"),
            tr_margin=("tr_margin", "mean"),
        )
        .reset_index()
    )


def aggregate_wasserstein(
    items: pd.DataFrame,
    *,
    resamples: int,
    seed: int,
) -> pd.DataFrame:
    semeval20 = items.loc[items["source_dataset"].eq("semeval20")]
    columns = ["base_w_late", "tr_w_late", "delta_w_late"]
    rows: list[dict[str, Any]] = []
    for model_name, group in semeval20.groupby("model_name", sort=True):
        distribution = bootstrap_mean_distribution(
            group[columns],
            resamples=resamples,
            seed=stable_seed(seed, "exp2_w", model_name),
        )
        row: dict[str, Any] = {
            "model_name": model_name,
            "dataset": "SemEval-2020",
            "n_d_risk": len(group),
            "bootstrap_reps": resamples,
            "bootstrap_seed_base": seed,
        }
        for column in columns:
            low, high = percentile_interval(
                distribution[:, columns.index(column)]
            )
            row[column] = float(group[column].mean())
            row[f"{column}_ci_low"] = low
            row[f"{column}_ci_high"] = high
        rows.append(row)
    return pd.DataFrame(rows)


def ensure_writable(paths: Sequence[Path], overwrite: bool) -> None:
    existing = [path for path in paths if path.exists()]
    if existing and not overwrite:
        raise FileExistsError(
            "Outputs already exist; pass --overwrite:\n"
            + "\n".join(map(str, existing))
        )


def main() -> None:
    args = parse_args()
    if args.bootstrap_reps <= 0:
        raise ValueError("--bootstrap_reps must be positive")
    root = args.root.expanduser().resolve()
    data_dir = args.data_dir.expanduser().resolve()
    output_dir = (
        args.output_dir.expanduser().resolve()
        if args.output_dir
        else root / "results" / "experiment2_aggregation"
    )
    model_slugs = resolve_model_slugs(
        root / "outputs_targeted_rebuttal",
        args.prompt_condition,
        args.models,
    )
    human = (
        load_human_distributions(data_dir / "semeval20.csv")
        if "semeval20" in args.datasets
        else None
    )

    item_frames: list[pd.DataFrame] = []
    layer_frames: list[pd.DataFrame] = []
    coverage_rows: list[dict[str, Any]] = []
    for model_slug in model_slugs:
        for dataset_name in args.datasets:
            item, layers, coverage = load_model_dataset(
                root=root,
                model_slug=model_slug,
                dataset_name=dataset_name,
                prompt_condition=args.prompt_condition,
                human=human,
            )
            item_frames.append(item.reset_index(drop=True))
            layer_frames.append(layers)
            coverage_rows.append(coverage)
            print(
                f"[EXP2] model={coverage['model_name']} "
                f"dataset={dataset_name} D_risk={coverage['d_risk_items']}"
            )

    items = pd.concat(item_frames, ignore_index=True, sort=False)
    layers = pd.concat(layer_frames, ignore_index=True, sort=False)
    cells = aggregate_cells(
        items,
        resamples=args.bootstrap_reps,
        seed=args.seed,
    )
    layerwise = aggregate_layerwise(layers)
    wasserstein = (
        aggregate_wasserstein(
            items,
            resamples=args.bootstrap_reps,
            seed=args.wasserstein_seed,
        )
        if "semeval20" in args.datasets
        else pd.DataFrame()
    )
    outputs = {
        "items": output_dir / "exp2_item_metrics.parquet",
        "coverage": output_dir / "exp2_coverage.csv",
        "cells": output_dir / "exp2_condition_metrics.csv",
        "layerwise": output_dir / "exp2_layerwise_margin.csv",
        "wasserstein": output_dir / "exp2_wasserstein_metrics.csv",
    }
    active_outputs = [
        path
        for key, path in outputs.items()
        if key != "wasserstein" or "semeval20" in args.datasets
    ]
    ensure_writable(active_outputs, args.overwrite)
    output_dir.mkdir(parents=True, exist_ok=True)
    items.to_parquet(outputs["items"], index=False)
    pd.DataFrame(coverage_rows).to_csv(outputs["coverage"], index=False)
    cells.to_csv(outputs["cells"], index=False)
    layerwise.to_csv(outputs["layerwise"], index=False)
    if "semeval20" in args.datasets:
        wasserstein.to_csv(outputs["wasserstein"], index=False)
    print(f"[SAVED] {output_dir}")


if __name__ == "__main__":
    main()
