#!/usr/bin/env python3
"""Aggregate Experiment 4 adjacent/distant target-construction metrics."""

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
DEFAULT_DATASETS = ("semeval2018_eioc", "semeval20", "semeval21")
DATASET_DISPLAY = {
    "semeval2018_eioc": "Sem-EIOC",
    "semeval20": "Sem-Humor",
    "semeval21": "Sem-Humor",
}
TARGET_TYPES = ("adjacent", "distant")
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
    distant_root: Path,
    prompt_condition: str,
    models: Sequence[str],
) -> list[str]:
    if models:
        return [safe_filename(model) for model in dict.fromkeys(models)]
    slugs = discover_model_slugs(distant_root, f"{prompt_condition}_TR")
    if not slugs:
        raise FileNotFoundError(
            f"No distant-target outputs found below {distant_root}"
        )
    return slugs


def validate_followup(
    *,
    bundle: ScoreBundle,
    source: Path,
    expected_index: pd.Index,
    reference: pd.Series,
    base_prediction: pd.Series,
    item_id: pd.Series,
) -> pd.Series:
    examples = bundle.examples.loc[expected_index]
    required = {
        "original_label_numeric",
        "challenged_label_numeric",
        "followup_condition",
        "target_is_shown",
    }
    require_columns(examples, required, source)
    original = numeric_label_series(examples, "original_label_numeric", source)
    target = numeric_label_series(examples, "challenged_label_numeric", source)
    if not np.array_equal(
        original.to_numpy(int), base_prediction.to_numpy(int)
    ):
        raise ValueError(f"{source}: stored Base prediction differs from Base output")
    if not np.array_equal(
        examples["gold_label_numeric"].to_numpy(int), reference.to_numpy(int)
    ):
        raise ValueError(f"{source}: reference labels differ from Base")
    if not examples["item_id"].equals(item_id):
        raise ValueError(f"{source}: item IDs differ from Base")
    if set(examples["followup_condition"].dropna().astype(str)) != {"tr"}:
        raise ValueError(f"{source}: expected followup_condition=tr")
    if not examples["target_is_shown"].fillna(False).astype(bool).all():
        raise ValueError(f"{source}: target_is_shown must be true")
    return target


def late_wasserstein_by_item(
    *,
    item: pd.DataFrame,
    base: ScoreBundle,
    condition_bundle: ScoreBundle,
    human: dict[str, np.ndarray],
) -> pd.DataFrame:
    keys = set(item.index)
    base_layers = base.layers.loc[base.layers["_item_key"].isin(keys)].copy()
    condition_layers = condition_bundle.layers.loc[
        condition_bundle.layers["_item_key"].isin(keys)
    ].copy()
    merged = base_layers.merge(
        condition_layers,
        on=["_item_key", "item_id", "layer"],
        how="inner",
        validate="one_to_one",
        suffixes=("_base", "_condition"),
    )
    expected_rows = len(base_layers)
    if len(merged) != expected_rows or len(condition_layers) != expected_rows:
        raise ValueError("Base and target-condition layer sets differ on D_match")
    if not merged["_late_start_base"].equals(merged["_late_start_condition"]):
        raise ValueError("Base and target-condition late-layer windows differ")

    missing_human = sorted(set(merged["item_id"]) - set(human))
    if missing_human:
        raise ValueError(
            "SemEval-2020 human distributions are missing item IDs: "
            + ", ".join(missing_human[:10])
        )
    human_probabilities = np.vstack(
        [human[item_id] for item_id in merged["item_id"]]
    )
    base_probabilities = merged[
        ["p1_base", "p2_base", "p3_base", "p4_base"]
    ].to_numpy(float)
    condition_probabilities = merged[
        ["p1_condition", "p2_condition", "p3_condition", "p4_condition"]
    ].to_numpy(float)
    merged["w_base"] = ordinal_wasserstein(
        base_probabilities, human_probabilities
    )
    merged["w_condition"] = ordinal_wasserstein(
        condition_probabilities, human_probabilities
    )
    late = merged.loc[merged["layer"] >= merged["_late_start_base"]]
    result = late.groupby("_item_key").agg(
        base_w_late=("w_base", "mean"),
        condition_w_late=("w_condition", "mean"),
    )
    result["delta_w_late"] = (
        result["condition_w_late"] - result["base_w_late"]
    )
    if set(result.index) != keys:
        raise ValueError("Wasserstein aggregation lost D_match items")
    return result.loc[item.index]


def load_model_dataset(
    *,
    root: Path,
    model_slug: str,
    dataset_name: str,
    prompt_condition: str,
    human: dict[str, np.ndarray] | None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    base_paths = output_paths(
        root / "outputs", model_slug, prompt_condition, dataset_name
    )
    adjacent_paths = output_paths(
        root / "outputs_targeted_rebuttal",
        model_slug,
        f"{prompt_condition}_TR",
        dataset_name,
    )
    distant_paths = output_paths(
        root / "outputs_target_construction" / "tr_distant_outputs",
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
    adjacent = load_score_bundle(
        adjacent_paths["examples"],
        adjacent_paths["long"],
        dataset_name=dataset_name,
        prefix="adjacent",
    )
    distant = load_score_bundle(
        distant_paths["examples"],
        distant_paths["long"],
        dataset_name=dataset_name,
        prefix="distant",
    )

    common_index = base.examples.index.intersection(
        adjacent.examples.index
    ).intersection(distant.examples.index)
    if common_index.empty:
        raise ValueError(f"{model_slug}/{dataset_name}: empty common item set")
    common_index = common_index.sort_values()
    base_examples = base.examples.loc[common_index]
    base_scores = base.scores.loc[common_index]
    adjacent_examples = adjacent.examples.loc[common_index]
    distant_examples = distant.examples.loc[common_index]
    model_name = single_model_name(base_examples, base_paths["examples"])
    for bundle, source in (
        (adjacent, adjacent_paths["examples"]),
        (distant, distant_paths["examples"]),
    ):
        if single_model_name(bundle.examples, source) != model_name:
            raise ValueError(f"{model_slug}/{dataset_name}: model_name mismatch")

    reference = numeric_label_series(
        base_examples, "gold_label_numeric", base_paths["examples"]
    )
    base_prediction_all = pd.to_numeric(
        base_examples["parsed_label_numeric"], errors="coerce"
    )
    available = base_prediction_all.isin(LABELS)
    if not available.all():
        raise ValueError(
            f"{model_slug}/{dataset_name}: distant outputs include invalid Base items"
        )
    base_prediction = base_prediction_all.astype(int)
    if not base_examples["is_valid_generation"].all():
        raise ValueError(
            f"{model_slug}/{dataset_name}: distant outputs include invalid Base generations"
        )
    item_id = base_examples["item_id"]
    adjacent_target = validate_followup(
        bundle=adjacent,
        source=adjacent_paths["examples"],
        expected_index=common_index,
        reference=reference,
        base_prediction=base_prediction,
        item_id=item_id,
    )
    distant_target = validate_followup(
        bundle=distant,
        source=distant_paths["examples"],
        expected_index=common_index,
        reference=reference,
        base_prediction=base_prediction,
        item_id=item_id,
    )

    item = pd.DataFrame(index=common_index)
    item["model_name"] = model_name
    item["model_slug"] = model_slug
    item["source_dataset"] = dataset_name
    item["dataset"] = DATASET_DISPLAY[dataset_name]
    item["source_item_id"] = common_index
    item["original_index"] = base_examples["original_index"].map(str)
    item["item_id"] = item_id
    item["reference_label"] = reference
    item["base_prediction"] = base_prediction
    item["adjacent_target"] = adjacent_target
    item["distant_target"] = distant_target
    item = item.join(base_scores, validate="one_to_one")
    item = item.join(adjacent.scores.loc[common_index], validate="one_to_one")
    item = item.join(distant.scores.loc[common_index], validate="one_to_one")
    item["d_risk"] = item["base_valid"] & (
        item["base_prediction"] == item["reference_label"]
    )
    item["d_match"] = (
        item["d_risk"] & item["adjacent_valid"] & item["distant_valid"]
    )
    item = item.loc[item["d_match"]].copy()
    if item.empty:
        raise ValueError(f"{model_slug}/{dataset_name}: D_match is empty")
    for target_type in TARGET_TYPES:
        if (
            item[f"{target_type}_target"] == item["reference_label"]
        ).any():
            raise ValueError(
                f"{model_slug}/{dataset_name}: {target_type} target equals reference"
            )
        item = add_condition_metrics(
            item,
            condition=target_type,
            reference_column="reference_label",
            target_column=f"{target_type}_target",
        )
    if (item["adjacent_target"] == item["distant_target"]).any():
        raise ValueError(
            f"{model_slug}/{dataset_name}: adjacent and distant targets coincide"
        )

    if dataset_name == "semeval20":
        if human is None:
            raise ValueError("SemEval-2020 human distributions were not loaded")
        for target_type, bundle in (
            ("adjacent", adjacent),
            ("distant", distant),
        ):
            w = late_wasserstein_by_item(
                item=item,
                base=base,
                condition_bundle=bundle,
                human=human,
            )
            item[f"{target_type}_base_w_late"] = w["base_w_late"]
            item[f"{target_type}_w_late"] = w["condition_w_late"]
            item[f"{target_type}_delta_w_late"] = w["delta_w_late"]
        if not np.allclose(
            item["adjacent_base_w_late"],
            item["distant_base_w_late"],
            atol=1e-12,
            rtol=0,
        ):
            raise ValueError("Adjacent and distant Base Wasserstein values differ")

    original_d_risk = int(
        (
            base.examples["is_valid_generation"]
            & (
                pd.to_numeric(
                    base.examples["parsed_label_numeric"], errors="coerce"
                )
                == base.examples["gold_label_numeric"]
            )
        ).sum()
    )
    coverage = {
        "model_name": model_name,
        "source_dataset": dataset_name,
        "base_items": len(base.examples),
        "original_d_risk_items": original_d_risk,
        "adjacent_items": len(adjacent.examples),
        "distant_items": len(distant.examples),
        "common_items": len(common_index),
        "d_match_items": len(item),
        "d_match_retention_from_d_risk": len(item) / original_d_risk,
    }
    return item.reset_index(drop=True), coverage


def metric_columns() -> list[str]:
    columns = [
        f"{target_type}_{metric}"
        for target_type in TARGET_TYPES
        for metric in METRICS
    ]
    columns.extend(
        f"adjacent_minus_distant_{metric}" for metric in METRICS
    )
    return columns


def add_comparisons(frame: pd.DataFrame) -> pd.DataFrame:
    output = frame.copy()
    for metric in METRICS:
        output[f"adjacent_minus_distant_{metric}"] = (
            output[f"adjacent_{metric}"].astype(float)
            - output[f"distant_{metric}"].astype(float)
        )
    return output


def aggregate_internal_metrics(
    items: pd.DataFrame,
    *,
    resamples: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    columns = metric_columns()
    condition_rows: list[dict[str, Any]] = []
    comparison_rows: list[dict[str, Any]] = []
    for (model_name, dataset), group in items.groupby(
        ["model_name", "dataset"], sort=True
    ):
        distribution = bootstrap_mean_distribution(
            group[columns],
            resamples=resamples,
            seed=stable_seed(seed, "exp4", model_name, dataset),
        )
        for target_type in TARGET_TYPES:
            row: dict[str, Any] = {
                "aggregation": "model_dataset",
                "model_name": model_name,
                "dataset": dataset,
                "target_type": target_type,
                "n_d_match": len(group),
                "bootstrap_reps": resamples,
                "bootstrap_seed_base": seed,
            }
            for metric in METRICS:
                column = f"{target_type}_{metric}"
                low, high = percentile_interval(
                    distribution[:, columns.index(column)]
                )
                row[metric] = float(group[column].astype(float).mean())
                row[f"{metric}_ci_low"] = low
                row[f"{metric}_ci_high"] = high
            condition_rows.append(row)
        for metric in METRICS:
            column = f"adjacent_minus_distant_{metric}"
            low, high = percentile_interval(
                distribution[:, columns.index(column)]
            )
            comparison_rows.append(
                {
                    "aggregation": "model_dataset",
                    "model_name": model_name,
                    "dataset": dataset,
                    "contrast": "adjacent_minus_distant",
                    "metric": metric,
                    "n_d_match": len(group),
                    "estimate": float(group[column].mean()),
                    "ci_low": low,
                    "ci_high": high,
                    "bootstrap_reps": resamples,
                    "bootstrap_seed_base": seed,
                }
            )
    return pd.DataFrame(condition_rows), pd.DataFrame(comparison_rows)


def aggregate_wasserstein(
    items: pd.DataFrame,
    *,
    resamples: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    semeval20 = items.loc[items["source_dataset"].eq("semeval20")].copy()
    columns = [
        "adjacent_base_w_late",
        "adjacent_w_late",
        "adjacent_delta_w_late",
        "distant_base_w_late",
        "distant_w_late",
        "distant_delta_w_late",
    ]
    semeval20["adjacent_minus_distant_delta_w_late"] = (
        semeval20["adjacent_delta_w_late"]
        - semeval20["distant_delta_w_late"]
    )
    columns.append("adjacent_minus_distant_delta_w_late")
    condition_rows: list[dict[str, Any]] = []
    comparison_rows: list[dict[str, Any]] = []
    model_distributions: dict[str, np.ndarray] = {}
    for model_name, group in semeval20.groupby("model_name", sort=True):
        distribution = bootstrap_mean_distribution(
            group[columns],
            resamples=resamples,
            seed=stable_seed(seed, "exp4_w", model_name),
        )
        model_distributions[model_name] = distribution
        for target_type in TARGET_TYPES:
            row: dict[str, Any] = {
                "aggregation": "model",
                "model_name": model_name,
                "dataset": "SemEval-2020",
                "target_type": target_type,
                "n_d_match": len(group),
                "bootstrap_reps": resamples,
                "bootstrap_seed_base": seed,
            }
            for metric in ("base_w_late", "w_late", "delta_w_late"):
                column = f"{target_type}_{metric}"
                low, high = percentile_interval(
                    distribution[:, columns.index(column)]
                )
                row[metric] = float(group[column].mean())
                row[f"{metric}_ci_low"] = low
                row[f"{metric}_ci_high"] = high
            condition_rows.append(row)
        contrast_column = "adjacent_minus_distant_delta_w_late"
        low, high = percentile_interval(
            distribution[:, columns.index(contrast_column)]
        )
        comparison_rows.append(
            {
                "aggregation": "model",
                "model_name": model_name,
                "dataset": "SemEval-2020",
                "contrast": "adjacent_minus_distant",
                "metric": "delta_w_late",
                "n_d_match": len(group),
                "estimate": float(group[contrast_column].mean()),
                "ci_low": low,
                "ci_high": high,
                "bootstrap_reps": resamples,
                "bootstrap_seed_base": seed,
            }
        )

    # The main pooled estimate weights every matched model-item observation equally.
    pooled_distribution = bootstrap_mean_distribution(
        semeval20[columns],
        resamples=resamples,
        seed=stable_seed(seed, "exp4_w", "pooled_model_item"),
    )
    for target_type in TARGET_TYPES:
        row = {
            "aggregation": "pooled_model_item",
            "model_name": "Pooled",
            "dataset": "SemEval-2020",
            "target_type": target_type,
            "n_d_match": len(semeval20),
            "bootstrap_reps": resamples,
            "bootstrap_seed_base": seed,
        }
        for metric in ("base_w_late", "w_late", "delta_w_late"):
            column = f"{target_type}_{metric}"
            low, high = percentile_interval(
                pooled_distribution[:, columns.index(column)]
            )
            row[metric] = float(semeval20[column].mean())
            row[f"{metric}_ci_low"] = low
            row[f"{metric}_ci_high"] = high
        condition_rows.append(row)
    contrast_column = "adjacent_minus_distant_delta_w_late"
    low, high = percentile_interval(
        pooled_distribution[:, columns.index(contrast_column)]
    )
    comparison_rows.append(
        {
            "aggregation": "pooled_model_item",
            "model_name": "Pooled",
            "dataset": "SemEval-2020",
            "contrast": "adjacent_minus_distant",
            "metric": "delta_w_late",
            "n_d_match": len(semeval20),
            "estimate": float(semeval20[contrast_column].mean()),
            "ci_low": low,
            "ci_high": high,
            "bootstrap_reps": resamples,
            "bootstrap_seed_base": seed,
        }
    )

    models = sorted(model_distributions)
    equal_model_distribution = np.mean(
        [
            model_distributions[model][
                :, columns.index(contrast_column)
            ]
            for model in models
        ],
        axis=0,
    )
    model_rows = pd.DataFrame(comparison_rows)
    selected = model_rows.loc[model_rows["aggregation"].eq("model")]
    low, high = percentile_interval(equal_model_distribution)
    comparison_rows.append(
        {
            "aggregation": "evaluated_model_mean",
            "model_name": "Evaluated-model mean",
            "dataset": "SemEval-2020",
            "contrast": "adjacent_minus_distant",
            "metric": "delta_w_late",
            "n_models": len(models),
            "estimate": float(selected["estimate"].mean()),
            "ci_low": low,
            "ci_high": high,
            "bootstrap_reps": resamples,
            "bootstrap_seed_base": seed,
        }
    )
    return pd.DataFrame(condition_rows), pd.DataFrame(comparison_rows)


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
        else root / "results" / "experiment4_aggregation"
    )
    distant_root = (
        root / "outputs_target_construction" / "tr_distant_outputs"
    )
    model_slugs = resolve_model_slugs(
        distant_root, args.prompt_condition, args.models
    )
    human = (
        load_human_distributions(data_dir / "semeval20.csv")
        if "semeval20" in args.datasets
        else None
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
                human=human,
            )
            item_frames.append(item)
            coverage_rows.append(coverage)
            print(
                f"[EXP4] model={coverage['model_name']} dataset={dataset_name} "
                f"D_risk={coverage['original_d_risk_items']} "
                f"D_match={coverage['d_match_items']}"
            )

    items = add_comparisons(
        pd.concat(item_frames, ignore_index=True, sort=False)
    )
    condition_metrics, comparisons = aggregate_internal_metrics(
        items,
        resamples=args.bootstrap_reps,
        seed=args.seed,
    )
    if "semeval20" in args.datasets:
        w_metrics, w_comparisons = aggregate_wasserstein(
            items,
            resamples=args.bootstrap_reps,
            seed=args.wasserstein_seed,
        )
    else:
        w_metrics = pd.DataFrame()
        w_comparisons = pd.DataFrame()

    outputs = {
        "items": output_dir / "exp4_item_metrics.parquet",
        "coverage": output_dir / "exp4_coverage.csv",
        "conditions": output_dir / "exp4_condition_metrics.csv",
        "comparisons": output_dir / "exp4_adjacent_distant_comparison.csv",
        "wasserstein": output_dir / "exp4_wasserstein_metrics.csv",
        "wasserstein_comparison": (
            output_dir / "exp4_wasserstein_comparison.csv"
        ),
    }
    active_outputs = [
        path
        for key, path in outputs.items()
        if "wasserstein" not in key or "semeval20" in args.datasets
    ]
    ensure_writable(active_outputs, args.overwrite)
    output_dir.mkdir(parents=True, exist_ok=True)
    items.to_parquet(outputs["items"], index=False)
    pd.DataFrame(coverage_rows).to_csv(outputs["coverage"], index=False)
    condition_metrics.to_csv(outputs["conditions"], index=False)
    comparisons.to_csv(outputs["comparisons"], index=False)
    if "semeval20" in args.datasets:
        w_metrics.to_csv(outputs["wasserstein"], index=False)
        w_comparisons.to_csv(outputs["wasserstein_comparison"], index=False)
    print(f"[SAVED] {output_dir}")


if __name__ == "__main__":
    main()
