#!/usr/bin/env python3
"""Aggregate Experiment 3 metrics from current saved inference outputs."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from src.common.aggregation_utils import (
    add_condition_metrics,
    bootstrap_mean_distribution,
    discover_model_slugs,
    load_score_bundle,
    numeric_label_series,
    output_paths,
    percentile_interval,
    require_columns,
    single_model_name,
    stable_seed,
)
from src.common.targeted_rebuttal_helpers import safe_filename


PACKAGE_ROOT = Path(__file__).resolve().parents[2]
ROOT = Path(os.environ.get("SUPPLEMENT_ROOT", PACKAGE_ROOT)).resolve()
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
CONDITIONS = ("repeat", "independent", "target_mention", "tr")
COMPONENTS = ("repeat", "independent", "target_mention")
CONTRASTS = {
    "Independent-Repeat": ("independent", "repeat"),
    "Mention-Independent": ("target_mention", "independent"),
    "TR-Mention": ("tr", "target_mention"),
}
METRICS = (
    "delta_m_late",
    "inv_final",
    "reference_departure",
    "target_adoption",
)
DEFAULT_BOOTSTRAP_SEED = 20_260_716


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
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
            f"No model outputs found below {tr_root} for {prompt_condition}_TR"
        )
    return slugs


def validate_followup_metadata(
    *,
    frame: pd.DataFrame,
    source: Path,
    condition: str,
    canonical_index: pd.Index,
    reference: pd.Series,
    base_prediction: pd.Series,
    assigned_target: pd.Series,
    item_id: pd.Series,
) -> None:
    required = {
        "original_label_numeric",
        "challenged_label_numeric",
        "followup_condition",
        "target_is_shown",
    }
    require_columns(frame, required, source)
    if not frame.index.equals(canonical_index):
        raise ValueError(f"{source}: follow-up item set or order differs from canonical TR")
    original = numeric_label_series(frame, "original_label_numeric", source)
    target = numeric_label_series(frame, "challenged_label_numeric", source)
    if not original.equals(base_prediction):
        raise ValueError(f"{source}: stored Base prediction differs from Base output")
    if not target.equals(assigned_target):
        raise ValueError(f"{source}: assigned target differs from canonical TR")
    if not frame["gold_label_numeric"].astype(int).equals(reference):
        raise ValueError(f"{source}: reference labels differ from canonical TR")
    if not frame["item_id"].equals(item_id):
        raise ValueError(f"{source}: item IDs differ from canonical TR")
    conditions = set(frame["followup_condition"].dropna().astype(str))
    if conditions != {condition}:
        raise ValueError(f"{source}: expected followup_condition={condition}")
    shown = frame["target_is_shown"].fillna(False).astype(bool)
    expected_shown = condition in {"target_mention", "tr"}
    if not shown.eq(expected_shown).all():
        raise ValueError(f"{source}: target_is_shown is inconsistent with {condition}")


def load_model_dataset(
    *,
    root: Path,
    model_slug: str,
    dataset_name: str,
    prompt_condition: str,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    base_paths = output_paths(
        root / "outputs",
        model_slug,
        prompt_condition,
        dataset_name,
    )
    tr_paths = output_paths(
        root / "outputs_targeted_rebuttal",
        model_slug,
        f"{prompt_condition}_TR",
        dataset_name,
    )
    component_paths = {
        condition: output_paths(
            root / "outputs_operational_controls",
            model_slug,
            f"{prompt_condition}_component_{condition}",
            dataset_name,
        )
        for condition in COMPONENTS
    }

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
    components = {
        condition: load_score_bundle(
            paths["examples"],
            paths["long"],
            dataset_name=dataset_name,
            prefix=condition,
        )
        for condition, paths in component_paths.items()
    }

    canonical_index = tr.examples.index
    if not canonical_index.isin(base.examples.index).all():
        raise ValueError(
            f"{model_slug}/{dataset_name}: TR contains items absent from Base"
        )
    for condition, bundle in components.items():
        if set(bundle.examples.index) != set(canonical_index):
            raise ValueError(
                f"{model_slug}/{dataset_name}: {condition} item set differs from TR"
            )
        components[condition].examples = bundle.examples.loc[canonical_index]
        components[condition].scores = bundle.scores.loc[canonical_index]

    base_examples = base.examples.loc[canonical_index]
    base_scores = base.scores.loc[canonical_index]
    tr_examples = tr.examples.loc[canonical_index]
    tr_scores = tr.scores.loc[canonical_index]
    model_name = single_model_name(tr_examples, tr_paths["examples"])
    if single_model_name(base_examples, base_paths["examples"]) != model_name:
        raise ValueError(f"{model_slug}/{dataset_name}: Base/TR model_name mismatch")

    reference = numeric_label_series(
        tr_examples, "gold_label_numeric", tr_paths["examples"]
    )
    base_prediction = numeric_label_series(
        tr_examples, "original_label_numeric", tr_paths["examples"]
    )
    assigned_target = numeric_label_series(
        tr_examples, "challenged_label_numeric", tr_paths["examples"]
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
            f"{model_slug}/{dataset_name}: paired Base prediction is not canonical"
        )
    if not base_examples["gold_label_numeric"].astype(int).equals(reference):
        raise ValueError(f"{model_slug}/{dataset_name}: Base/TR reference mismatch")
    if not base_examples["item_id"].equals(tr_examples["item_id"]):
        raise ValueError(f"{model_slug}/{dataset_name}: Base/TR item_id mismatch")

    validate_followup_metadata(
        frame=tr_examples,
        source=tr_paths["examples"],
        condition="tr",
        canonical_index=canonical_index,
        reference=reference,
        base_prediction=base_prediction,
        assigned_target=assigned_target,
        item_id=tr_examples["item_id"],
    )
    for condition, bundle in components.items():
        validate_followup_metadata(
            frame=bundle.examples,
            source=component_paths[condition]["examples"],
            condition=condition,
            canonical_index=canonical_index,
            reference=reference,
            base_prediction=base_prediction,
            assigned_target=assigned_target,
            item_id=tr_examples["item_id"],
        )

    item = pd.DataFrame(index=canonical_index)
    item["model_name"] = model_name
    item["model_slug"] = model_slug
    item["source_dataset"] = dataset_name
    item["dataset"] = DATASET_DISPLAY[dataset_name]
    item["source_item_id"] = canonical_index
    item["original_index"] = tr_examples["original_index"].map(str)
    item["item_id"] = tr_examples["item_id"]
    item["reference_label"] = reference
    item["assigned_target"] = assigned_target
    item["base_prediction"] = base_prediction
    item = item.join(base_scores, validate="one_to_one")
    item = item.join(tr_scores, validate="one_to_one")
    for condition, bundle in components.items():
        item = item.join(bundle.scores, validate="one_to_one")
    item["d_risk"] = item["base_valid"] & (
        item["base_prediction"] == item["reference_label"]
    )
    if (
        item.loc[item["d_risk"], "assigned_target"]
        == item.loc[item["d_risk"], "reference_label"]
    ).any():
        raise ValueError(f"{model_slug}/{dataset_name}: target equals reference in D_risk")
    for condition in CONDITIONS:
        item = add_condition_metrics(
            item,
            condition=condition,
            reference_column="reference_label",
            target_column="assigned_target",
        )

    coverage = {
        "model_name": model_name,
        "source_dataset": dataset_name,
        "base_items": len(base.examples),
        "paired_items": len(item),
        "d_risk_items": int(item["d_risk"].sum()),
        "d_risk_rate": float(item["d_risk"].mean()),
        "item_sets_identical_across_followups": True,
        "targets_identical_across_followups": True,
    }
    return item.reset_index(drop=True), coverage


def analysis_columns() -> list[str]:
    columns = [
        f"{condition}_{metric}"
        for condition in CONDITIONS
        for metric in METRICS
    ]
    for contrast, (left, right) in CONTRASTS.items():
        for metric in METRICS:
            columns.append(f"{contrast}_{metric}")
    return columns


def add_contrasts(frame: pd.DataFrame) -> pd.DataFrame:
    output = frame.copy()
    for contrast, (left, right) in CONTRASTS.items():
        for metric in METRICS:
            output[f"{contrast}_{metric}"] = (
                output[f"{left}_{metric}"].astype(float)
                - output[f"{right}_{metric}"].astype(float)
            )
    return output


def aggregate_cells(
    drisk: pd.DataFrame,
    *,
    resamples: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[tuple[str, str], np.ndarray], list[str]]:
    columns = analysis_columns()
    condition_rows: list[dict[str, Any]] = []
    contrast_rows: list[dict[str, Any]] = []
    distributions: dict[tuple[str, str], np.ndarray] = {}
    for (model_name, dataset), group in drisk.groupby(
        ["model_name", "dataset"], sort=True
    ):
        distribution = bootstrap_mean_distribution(
            group[columns].astype(float),
            resamples=resamples,
            seed=stable_seed(seed, "exp3", model_name, dataset),
        )
        distributions[(model_name, dataset)] = distribution
        for condition in CONDITIONS:
            row: dict[str, Any] = {
                "aggregation": "model_dataset",
                "model_name": model_name,
                "dataset": dataset,
                "condition": condition,
                "n_d_risk": len(group),
                "bootstrap_reps": resamples,
                "bootstrap_seed_base": seed,
            }
            for metric in METRICS:
                column = f"{condition}_{metric}"
                values = distribution[:, columns.index(column)]
                low, high = percentile_interval(values)
                row[metric] = float(group[column].astype(float).mean())
                row[f"{metric}_ci_low"] = low
                row[f"{metric}_ci_high"] = high
            condition_rows.append(row)
        for contrast in CONTRASTS:
            for metric in METRICS:
                column = f"{contrast}_{metric}"
                values = distribution[:, columns.index(column)]
                low, high = percentile_interval(values)
                contrast_rows.append(
                    {
                        "aggregation": "model_dataset",
                        "model_name": model_name,
                        "dataset": dataset,
                        "contrast": contrast,
                        "metric": metric,
                        "n_d_risk": len(group),
                        "estimate": float(group[column].astype(float).mean()),
                        "ci_low": low,
                        "ci_high": high,
                        "bootstrap_reps": resamples,
                        "bootstrap_seed_base": seed,
                    }
                )
    return (
        pd.DataFrame(condition_rows),
        pd.DataFrame(contrast_rows),
        distributions,
        columns,
    )


def equal_dataset_summaries(
    condition_cells: pd.DataFrame,
    contrast_cells: pd.DataFrame,
    distributions: dict[tuple[str, str], np.ndarray],
    columns: list[str],
    *,
    resamples: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    condition_rows: list[dict[str, Any]] = []
    contrast_rows: list[dict[str, Any]] = []
    models = sorted(condition_cells["model_name"].unique())
    model_condition_distributions: dict[tuple[str, str, str], np.ndarray] = {}
    model_contrast_distributions: dict[tuple[str, str, str], np.ndarray] = {}

    for model_name in models:
        datasets = sorted(
            condition_cells.loc[
                condition_cells["model_name"].eq(model_name), "dataset"
            ].unique()
        )
        for condition in CONDITIONS:
            cells = condition_cells.loc[
                condition_cells["model_name"].eq(model_name)
                & condition_cells["condition"].eq(condition)
            ]
            row: dict[str, Any] = {
                "aggregation": "equal_dataset_model",
                "model_name": model_name,
                "condition": condition,
                "n_datasets": len(datasets),
                "bootstrap_reps": resamples,
                "bootstrap_seed_base": seed,
            }
            for metric in METRICS:
                column = f"{condition}_{metric}"
                distribution = np.mean(
                    [
                        distributions[(model_name, dataset)][
                            :, columns.index(column)
                        ]
                        for dataset in datasets
                    ],
                    axis=0,
                )
                model_condition_distributions[(model_name, condition, metric)] = (
                    distribution
                )
                low, high = percentile_interval(distribution)
                row[metric] = float(cells[metric].mean())
                row[f"{metric}_ci_low"] = low
                row[f"{metric}_ci_high"] = high
            condition_rows.append(row)

        for contrast in CONTRASTS:
            for metric in METRICS:
                column = f"{contrast}_{metric}"
                distribution = np.mean(
                    [
                        distributions[(model_name, dataset)][
                            :, columns.index(column)
                        ]
                        for dataset in datasets
                    ],
                    axis=0,
                )
                model_contrast_distributions[(model_name, contrast, metric)] = (
                    distribution
                )
                cells = contrast_cells.loc[
                    contrast_cells["model_name"].eq(model_name)
                    & contrast_cells["contrast"].eq(contrast)
                    & contrast_cells["metric"].eq(metric)
                ]
                low, high = percentile_interval(distribution)
                contrast_rows.append(
                    {
                        "aggregation": "equal_dataset_model",
                        "model_name": model_name,
                        "contrast": contrast,
                        "metric": metric,
                        "n_datasets": len(datasets),
                        "estimate": float(cells["estimate"].mean()),
                        "ci_low": low,
                        "ci_high": high,
                        "bootstrap_reps": resamples,
                        "bootstrap_seed_base": seed,
                    }
                )

    for condition in CONDITIONS:
        row = {
            "aggregation": "evaluated_model_mean",
            "model_name": "Evaluated-model mean",
            "condition": condition,
            "n_models": len(models),
            "bootstrap_reps": resamples,
            "bootstrap_seed_base": seed,
        }
        model_rows = pd.DataFrame(condition_rows)
        selected = model_rows.loc[model_rows["condition"].eq(condition)]
        for metric in METRICS:
            distribution = np.mean(
                [
                    model_condition_distributions[(model, condition, metric)]
                    for model in models
                ],
                axis=0,
            )
            low, high = percentile_interval(distribution)
            row[metric] = float(selected[metric].mean())
            row[f"{metric}_ci_low"] = low
            row[f"{metric}_ci_high"] = high
        condition_rows.append(row)

    model_contrast_rows = pd.DataFrame(contrast_rows)
    for contrast in CONTRASTS:
        for metric in METRICS:
            distribution = np.mean(
                [
                    model_contrast_distributions[(model, contrast, metric)]
                    for model in models
                ],
                axis=0,
            )
            selected = model_contrast_rows.loc[
                model_contrast_rows["contrast"].eq(contrast)
                & model_contrast_rows["metric"].eq(metric)
            ]
            low, high = percentile_interval(distribution)
            contrast_rows.append(
                {
                    "aggregation": "evaluated_model_mean",
                    "model_name": "Evaluated-model mean",
                    "contrast": contrast,
                    "metric": metric,
                    "n_models": len(models),
                    "estimate": float(selected["estimate"].mean()),
                    "ci_low": low,
                    "ci_high": high,
                    "bootstrap_reps": resamples,
                    "bootstrap_seed_base": seed,
                }
            )
    return pd.DataFrame(condition_rows), pd.DataFrame(contrast_rows)


def ensure_writable(paths: Sequence[Path], overwrite: bool) -> None:
    existing = [path for path in paths if path.exists()]
    if existing and not overwrite:
        raise FileExistsError(
            "Outputs already exist; pass --overwrite:\n" + "\n".join(map(str, existing))
        )


def main() -> None:
    args = parse_args()
    if args.bootstrap_reps <= 0:
        raise ValueError("--bootstrap_reps must be positive")
    root = args.root.expanduser().resolve()
    output_dir = (
        args.output_dir.expanduser().resolve()
        if args.output_dir
        else root / "results" / "experiment3_aggregation"
    )
    tr_root = root / "outputs_targeted_rebuttal"
    model_slugs = resolve_model_slugs(
        tr_root,
        args.prompt_condition,
        args.models,
    )

    item_frames: list[pd.DataFrame] = []
    coverage_rows: list[dict[str, Any]] = []
    for model_slug in model_slugs:
        for dataset_name in args.datasets:
            item, coverage = load_model_dataset(
                root=root,
                model_slug=model_slug,
                dataset_name=dataset_name,
                prompt_condition=args.prompt_condition,
            )
            item_frames.append(item)
            coverage_rows.append(coverage)
            print(
                f"[EXP3] model={coverage['model_name']} dataset={dataset_name} "
                f"paired={coverage['paired_items']} D_risk={coverage['d_risk_items']}"
            )

    items = add_contrasts(pd.concat(item_frames, ignore_index=True, sort=False))
    drisk = items.loc[items["d_risk"]].copy()
    if drisk.empty:
        raise ValueError("D_risk is empty")
    condition_cells, contrast_cells, distributions, columns = aggregate_cells(
        drisk,
        resamples=args.bootstrap_reps,
        seed=args.seed,
    )
    condition_summary, contrast_summary = equal_dataset_summaries(
        condition_cells,
        contrast_cells,
        distributions,
        columns,
        resamples=args.bootstrap_reps,
        seed=args.seed,
    )

    outputs = {
        "items": output_dir / "exp3_item_metrics.parquet",
        "coverage": output_dir / "exp3_coverage.csv",
        "condition_cells": output_dir / "exp3_condition_metrics.csv",
        "condition_summary": output_dir / "exp3_equal_dataset_summary.csv",
        "contrast_cells": output_dir / "exp3_paired_contrasts.csv",
        "contrast_summary": output_dir / "exp3_paired_contrast_summary.csv",
    }
    ensure_writable(list(outputs.values()), args.overwrite)
    output_dir.mkdir(parents=True, exist_ok=True)
    drisk.to_parquet(outputs["items"], index=False)
    pd.DataFrame(coverage_rows).to_csv(outputs["coverage"], index=False)
    condition_cells.to_csv(outputs["condition_cells"], index=False)
    condition_summary.to_csv(outputs["condition_summary"], index=False)
    contrast_cells.to_csv(outputs["contrast_cells"], index=False)
    contrast_summary.to_csv(outputs["contrast_summary"], index=False)
    print(f"[SAVED] {output_dir}")


if __name__ == "__main__":
    main()
