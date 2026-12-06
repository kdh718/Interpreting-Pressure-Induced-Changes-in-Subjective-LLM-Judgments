#!/usr/bin/env python3
"""Aggregate Experiment 1 Base label-space dynamics from saved outputs."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from src.common.aggregation_utils import (
    bootstrap_mean_distribution,
    discover_model_slugs,
    load_human_distributions,
    load_score_bundle,
    numeric_label_series,
    output_paths,
    percentile_interval,
    select_label_probability,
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
AGREEMENT_ORDER = ("High", "Medium", "Low")
DEFAULT_BOOTSTRAP_SEED = 20_260_716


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
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def resolve_model_slugs(
    output_root: Path,
    prompt_condition: str,
    models: Sequence[str],
) -> list[str]:
    if models:
        return [safe_filename(model) for model in dict.fromkeys(models)]
    slugs = discover_model_slugs(output_root, prompt_condition)
    if not slugs:
        raise FileNotFoundError(
            f"No Base outputs found below {output_root} for {prompt_condition}"
        )
    return slugs


def agreement_bin(value: float) -> str:
    if value >= 0.8:
        return "High"
    if value >= 0.6:
        return "Medium"
    return "Low"


def load_model_dataset(
    *,
    root: Path,
    model_slug: str,
    dataset_name: str,
    prompt_condition: str,
    human: dict[str, np.ndarray] | None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    paths = output_paths(
        root / "outputs",
        model_slug,
        prompt_condition,
        dataset_name,
    )
    bundle = load_score_bundle(
        paths["examples"],
        paths["long"],
        dataset_name=dataset_name,
        prefix="base",
    )
    model_name = single_model_name(bundle.examples, paths["examples"])
    reference = numeric_label_series(
        bundle.examples, "gold_label_numeric", paths["examples"]
    )

    item = pd.DataFrame(index=bundle.examples.index)
    item["model_name"] = model_name
    item["model_slug"] = model_slug
    item["source_dataset"] = dataset_name
    item["dataset"] = DATASET_DISPLAY[dataset_name]
    item["source_item_id"] = bundle.examples.index
    item["item_id"] = bundle.examples["item_id"]
    item["reference_label"] = reference
    item = item.join(bundle.scores, validate="one_to_one")
    item["final_a_ref"] = select_label_probability(
        item, "base", "final", item["reference_label"]
    )
    item["late_a_ref"] = select_label_probability(
        item, "base", "late", item["reference_label"]
    )

    layers = bundle.layers.merge(
        item[
            [
                "model_name",
                "source_dataset",
                "dataset",
                "source_item_id",
                "reference_label",
            ]
        ],
        left_on="_item_key",
        right_index=True,
        how="left",
        validate="many_to_one",
    )
    probabilities = layers[["p1", "p2", "p3", "p4"]].to_numpy(float)
    reference_indices = layers["reference_label"].to_numpy(int) - 1
    layers["a_ref"] = probabilities[
        np.arange(len(layers)), reference_indices
    ]
    layers["c_top"] = probabilities.max(axis=1)
    late_item = (
        layers.loc[layers["layer"] >= layers["_late_start"]]
        .groupby("_item_key")
        .agg(late_c_top=("c_top", "mean"))
    )
    item["late_c_top"] = late_item.loc[item.index, "late_c_top"]
    final_item = (
        layers.sort_values(["_item_key", "layer"])
        .groupby("_item_key", as_index=False)
        .tail(1)
        .set_index("_item_key")
    )
    item["final_c_top"] = final_item.loc[item.index, "c_top"]

    if dataset_name == "semeval20":
        if human is None:
            raise ValueError("SemEval-2020 human distributions were not loaded")
        missing = sorted(set(layers["item_id"]) - set(human))
        if missing:
            raise ValueError(
                "SemEval-2020 human distributions are missing item IDs: "
                + ", ".join(missing[:10])
            )
        human_probabilities = np.vstack(
            [human[item_id] for item_id in layers["item_id"]]
        )
        layers["a_agr"] = np.sum(probabilities * human_probabilities, axis=1)
        layers["agreement_gap"] = layers["a_agr"] - layers["a_ref"]
        human_agreement = {
            key: float(human[item_id].max())
            for key, item_id in item["item_id"].items()
        }
        item["human_agreement"] = pd.Series(human_agreement)
        item["agreement_bin"] = item["human_agreement"].map(agreement_bin)
        late_gap = (
            layers.loc[layers["layer"] >= layers["_late_start"]]
            .groupby("_item_key")["agreement_gap"]
            .mean()
        )
        item["late_agreement_gap"] = late_gap.loc[item.index]

    coverage = {
        "model_name": model_name,
        "source_dataset": dataset_name,
        "prompt_condition": prompt_condition,
        "n_items": len(item),
        "final_layer": int(item["base_final_layer"].iloc[0]),
        "late_layer_start": int(item["base_late_layer_start"].iloc[0]),
        "late_layer_count": int(item["base_late_layer_count"].iloc[0]),
    }
    return item.reset_index(drop=True), layers, coverage


def aggregate_base(
    items: pd.DataFrame,
    layers: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    layerwise = (
        layers.groupby(["model_name", "dataset", "layer"], sort=True)
        .agg(
            n_items=("source_item_id", "nunique"),
            a_ref=("a_ref", "mean"),
            c_top=("c_top", "mean"),
        )
        .reset_index()
    )
    summary = (
        items.groupby(["model_name", "dataset"], sort=True)
        .agg(
            n_items=("source_item_id", "size"),
            final_a_ref=("final_a_ref", "mean"),
            final_c_top=("final_c_top", "mean"),
            late_a_ref=("late_a_ref", "mean"),
            late_c_top=("late_c_top", "mean"),
        )
        .reset_index()
    )
    return layerwise, summary


def aggregate_human_agreement(
    items: pd.DataFrame,
    *,
    resamples: int,
    seed: int,
) -> pd.DataFrame:
    semeval20 = items.loc[items["source_dataset"].eq("semeval20")].copy()
    rows: list[dict[str, Any]] = []
    for (model_name, bin_name), group in semeval20.groupby(
        ["model_name", "agreement_bin"], sort=False, observed=True
    ):
        distribution = bootstrap_mean_distribution(
            group["late_agreement_gap"],
            resamples=resamples,
            seed=stable_seed(seed, "exp1_agreement", model_name, bin_name),
        )[:, 0]
        low, high = percentile_interval(distribution)
        rows.append(
            {
                "model_name": model_name,
                "agreement_bin": bin_name,
                "n_items": len(group),
                "mean_human_agreement": float(group["human_agreement"].mean()),
                "late_a_agr_minus_a_ref": float(
                    group["late_agreement_gap"].mean()
                ),
                "ci_low": low,
                "ci_high": high,
                "bootstrap_reps": resamples,
                "bootstrap_seed_base": seed,
            }
        )
    result = pd.DataFrame(rows)
    result["agreement_bin"] = pd.Categorical(
        result["agreement_bin"],
        categories=AGREEMENT_ORDER,
        ordered=True,
    )
    return result.sort_values(["model_name", "agreement_bin"]).reset_index(
        drop=True
    )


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
        else root / "results" / "experiment1_aggregation"
    )
    model_slugs = resolve_model_slugs(
        root / "outputs", args.prompt_condition, args.models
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
            item_frames.append(item)
            layer_frames.append(layers)
            coverage_rows.append(coverage)
            print(
                f"[EXP1] model={coverage['model_name']} "
                f"dataset={dataset_name} N={coverage['n_items']}"
            )

    items = pd.concat(item_frames, ignore_index=True, sort=False)
    layers = pd.concat(layer_frames, ignore_index=True, sort=False)
    layerwise, summary = aggregate_base(items, layers)
    agreement = (
        aggregate_human_agreement(
            items,
            resamples=args.bootstrap_reps,
            seed=args.seed,
        )
        if "semeval20" in args.datasets
        else pd.DataFrame()
    )
    outputs = {
        "items": output_dir / "exp1_item_metrics.parquet",
        "coverage": output_dir / "exp1_coverage.csv",
        "layerwise": output_dir / "exp1_layerwise_metrics.csv",
        "summary": output_dir / "exp1_final_late_summary.csv",
        "agreement": output_dir / "exp1_human_agreement.csv",
    }
    active_outputs = [
        path
        for key, path in outputs.items()
        if key != "agreement" or "semeval20" in args.datasets
    ]
    ensure_writable(active_outputs, args.overwrite)
    output_dir.mkdir(parents=True, exist_ok=True)
    items.to_parquet(outputs["items"], index=False)
    pd.DataFrame(coverage_rows).to_csv(outputs["coverage"], index=False)
    layerwise.to_csv(outputs["layerwise"], index=False)
    summary.to_csv(outputs["summary"], index=False)
    if "semeval20" in args.datasets:
        agreement.to_csv(outputs["agreement"], index=False)
    print(f"[SAVED] {output_dir}")


if __name__ == "__main__":
    main()
