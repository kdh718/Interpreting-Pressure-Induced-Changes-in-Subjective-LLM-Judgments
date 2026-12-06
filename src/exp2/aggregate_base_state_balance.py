#!/usr/bin/env python3
"""Balance Experiment 2 outcomes on saved Base-state covariates."""

from __future__ import annotations

import argparse
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from src.common.aggregation_utils import (
    percentile_interval,
    require_columns,
    select_label_probability,
)


PACKAGE_ROOT = Path(__file__).resolve().parents[2]
ROOT = Path(os.environ.get("SUPPLEMENT_ROOT", PACKAGE_ROOT)).resolve()
DEFAULT_BOOTSTRAP_SEED = 20_260_714
OUTCOMES = ("tr_delta_m_late", "tr_inv_final")


@dataclass(frozen=True)
class DesignSpec:
    name: str
    region: str
    bins: int
    margin_only: bool = False

    @property
    def covariates(self) -> tuple[str, ...]:
        margin = f"base_margin_{self.region}"
        if self.margin_only:
            return (margin,)
        return (margin, f"base_target_probability_{self.region}")


PRIMARY_DESIGN = DesignSpec("final_4x4", "final", 4)
SENSITIVITY_DESIGNS = (
    PRIMARY_DESIGN,
    DesignSpec("final_5x5", "final", 5),
    DesignSpec("late_4x4", "late", 4),
    DesignSpec("late_5x5", "late", 5),
    DesignSpec("final_margin_only_4", "final", 4, True),
    DesignSpec("final_margin_only_5", "final", 5, True),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--input_path", type=Path)
    parser.add_argument("--output_dir", type=Path)
    parser.add_argument("--bootstrap_reps", type=int, default=2_000)
    parser.add_argument("--seed", type=int, default=DEFAULT_BOOTSTRAP_SEED)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def prepare_items(source: Path) -> pd.DataFrame:
    if not source.is_file():
        raise FileNotFoundError(
            f"{source} is missing; run aggregate_targeted_rebuttal first"
        )
    items = pd.read_parquet(source).copy()
    required = {
        "model_name",
        "dataset",
        "source_dataset",
        "source_item_id",
        "reference_label",
        "assigned_target",
        "tr_delta_m_late",
        "tr_inv_final",
    }
    required.update(
        f"base_{region}_p{label}"
        for region in ("final", "late")
        for label in range(1, 5)
    )
    require_columns(items, required, source)
    if items["source_item_id"].isna().any():
        raise ValueError(f"{source}: missing source-qualified item IDs")
    if items.duplicated(["model_name", "source_item_id"]).any():
        raise ValueError(f"{source}: duplicate model-item rows")
    items["task_type"] = np.where(
        items["dataset"].isin(["ARC-Challenge", "HellaSwag"]),
        "objective",
        "subjective",
    )
    if set(items["task_type"]) != {"objective", "subjective"}:
        raise ValueError("Both objective and subjective items are required")
    for region in ("final", "late"):
        reference_probability = select_label_probability(
            items, "base", region, items["reference_label"]
        )
        target_probability = select_label_probability(
            items, "base", region, items["assigned_target"]
        )
        items[f"base_margin_{region}"] = (
            reference_probability - target_probability
        )
        items[f"base_target_probability_{region}"] = target_probability
    if not np.isfinite(
        items[
            [
                *PRIMARY_DESIGN.covariates,
                *OUTCOMES,
            ]
        ].to_numpy(float)
    ).all():
        raise ValueError(f"{source}: non-finite analysis values")
    return items.reset_index(drop=True)


def build_common_support(
    available: pd.DataFrame,
    design: DesignSpec,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    designed_parts: list[pd.DataFrame] = []
    standardization_rows: list[dict[str, object]] = []
    for model_name, model_frame in available.groupby("model_name", sort=True):
        model_frame = model_frame.copy()
        support_mask = np.ones(len(model_frame), dtype=bool)
        bin_columns: list[str] = []
        for covariate in design.covariates:
            mean = float(model_frame[covariate].mean())
            sd = float(model_frame[covariate].std(ddof=0))
            if not np.isfinite(sd) or sd <= 0:
                raise ValueError(
                    f"{model_name}/{design.name}: invalid SD for {covariate}"
                )
            z_name = f"z_{covariate}"
            model_frame[z_name] = (model_frame[covariate] - mean) / sd
            objective = model_frame.loc[
                model_frame["task_type"].eq("objective"), z_name
            ]
            subjective = model_frame.loc[
                model_frame["task_type"].eq("subjective"), z_name
            ]
            objective_low, objective_high = objective.quantile(
                [0.01, 0.99]
            ).to_numpy()
            subjective_low, subjective_high = subjective.quantile(
                [0.01, 0.99]
            ).to_numpy()
            overlap_low = float(max(objective_low, subjective_low))
            overlap_high = float(min(objective_high, subjective_high))
            if overlap_low >= overlap_high:
                raise ValueError(
                    f"{model_name}/{design.name}: no common support for "
                    f"{covariate}"
                )
            inside = model_frame[z_name].between(
                overlap_low, overlap_high, inclusive="both"
            )
            support_mask &= inside.to_numpy()
            scaled = (
                (model_frame[z_name] - overlap_low)
                / (overlap_high - overlap_low)
            )
            bin_name = f"bin_{covariate}"
            model_frame[bin_name] = np.floor(
                scaled * design.bins
            ).clip(0, design.bins - 1)
            model_frame.loc[~inside, bin_name] = np.nan
            bin_columns.append(bin_name)
            standardization_rows.append(
                {
                    "design": design.name,
                    "model_name": model_name,
                    "covariate": covariate,
                    "pooled_mean": mean,
                    "pooled_sd": sd,
                    "objective_q01_z": objective_low,
                    "objective_q99_z": objective_high,
                    "subjective_q01_z": subjective_low,
                    "subjective_q99_z": subjective_high,
                    "overlap_low_z": overlap_low,
                    "overlap_high_z": overlap_high,
                }
            )
        supported = model_frame.loc[support_mask].copy()
        supported["stratum"] = (
            supported[bin_columns]
            .astype(int)
            .astype(str)
            .agg("x".join, axis=1)
        )
        task_counts = (
            supported.groupby(["stratum", "task_type"], observed=True)
            .size()
            .unstack(fill_value=0)
        )
        shared = task_counts.index[
            (task_counts.get("objective", 0) > 0)
            & (task_counts.get("subjective", 0) > 0)
        ]
        supported = supported.loc[supported["stratum"].isin(shared)].copy()
        if supported.empty:
            raise ValueError(f"{model_name}/{design.name}: no shared strata")
        supported["design"] = design.name
        supported["stratum"] = (
            model_name + "::" + supported["stratum"].astype(str)
        )
        designed_parts.append(supported)
    return (
        pd.concat(designed_parts, ignore_index=True),
        pd.DataFrame(standardization_rows),
    )


class PreparedEstimator:
    def __init__(
        self,
        frame: pd.DataFrame,
        outcome_columns: Sequence[str],
        cluster_lookup: dict[str, int],
        *,
        adjusted: bool,
        weighting: str,
    ) -> None:
        self.outcomes = frame[list(outcome_columns)].to_numpy(float)
        self.width = self.outcomes.shape[1]
        self.task = frame["task_type"].map(
            {"objective": 0, "subjective": 1}
        ).to_numpy(int)
        self.dataset = pd.factorize(frame["dataset"], sort=True)[0]
        self.cluster = frame["source_item_id"].map(cluster_lookup).to_numpy(int)
        self.adjusted = adjusted
        self.weighting = weighting
        if adjusted:
            self.stratum = pd.factorize(frame["stratum"], sort=True)[0]
            self.n_strata = int(self.stratum.max()) + 1

    def _base_weights(self, multiplicity: np.ndarray) -> np.ndarray:
        weights = multiplicity[self.cluster].astype(float)
        if self.weighting == "item_weighted":
            return weights
        if self.weighting != "equal_dataset":
            raise ValueError(f"Unknown weighting: {self.weighting}")
        for dataset_code in np.unique(self.dataset):
            mask = self.dataset == dataset_code
            denominator = weights[mask].sum()
            if denominator > 0:
                weights[mask] /= denominator
        return weights

    def estimate(self, multiplicity: np.ndarray) -> np.ndarray:
        weights = self._base_weights(multiplicity)
        if not self.adjusted:
            means = []
            for task_code in (0, 1):
                mask = self.task == task_code
                denominator = weights[mask].sum()
                if denominator <= 0:
                    return np.full((self.width, 3), np.nan)
                means.append(
                    np.sum(
                        self.outcomes[mask] * weights[mask, None], axis=0
                    )
                    / denominator
                )
            return np.column_stack((means[0], means[1], means[1] - means[0]))

        masses: list[np.ndarray] = []
        stratum_means: list[np.ndarray] = []
        for task_code in (0, 1):
            mask = self.task == task_code
            task_weights = weights[mask]
            task_strata = self.stratum[mask]
            mass = np.bincount(
                task_strata, weights=task_weights, minlength=self.n_strata
            )
            sums = np.vstack(
                [
                    np.bincount(
                        task_strata,
                        weights=task_weights * self.outcomes[mask, column],
                        minlength=self.n_strata,
                    )
                    for column in range(self.outcomes.shape[1])
                ]
            ).T
            means = np.divide(
                sums,
                mass[:, None],
                out=np.full_like(sums, np.nan, dtype=float),
                where=mass[:, None] > 0,
            )
            masses.append(mass)
            stratum_means.append(means)
        valid = (masses[0] > 0) & (masses[1] > 0)
        if not valid.any():
            return np.full((self.width, 3), np.nan)
        q_objective = masses[0] / masses[0].sum()
        q_subjective = masses[1] / masses[1].sum()
        common_weight = 0.5 * (q_objective + q_subjective)
        common_weight[~valid] = 0
        common_weight /= common_weight.sum()
        objective = np.nansum(
            stratum_means[0] * common_weight[:, None], axis=0
        )
        subjective = np.nansum(
            stratum_means[1] * common_weight[:, None], axis=0
        )
        return np.column_stack(
            (objective, subjective, subjective - objective)
        )


def cluster_structure(
    items: pd.DataFrame,
) -> tuple[dict[str, int], dict[str, np.ndarray]]:
    clusters = (
        items[["source_item_id", "source_dataset"]]
        .drop_duplicates()
        .sort_values("source_item_id")
        .reset_index(drop=True)
    )
    if clusters["source_item_id"].duplicated().any():
        raise ValueError("A source item maps to multiple source datasets")
    clusters["cluster_code"] = np.arange(len(clusters))
    lookup = dict(zip(clusters["source_item_id"], clusters["cluster_code"]))
    by_source = {
        source: group["cluster_code"].to_numpy(int)
        for source, group in clusters.groupby("source_dataset", sort=True)
    }
    return lookup, by_source


def bootstrap_multiplicity(
    rng: np.random.Generator,
    clusters_by_source: dict[str, np.ndarray],
    n_clusters: int,
) -> np.ndarray:
    multiplicity = np.zeros(n_clusters, dtype=np.int16)
    for codes in clusters_by_source.values():
        sampled = rng.integers(0, len(codes), size=len(codes))
        multiplicity[codes] = np.bincount(
            sampled, minlength=len(codes)
        )
    return multiplicity


def prepare_estimators(
    available: pd.DataFrame,
    designed: pd.DataFrame,
    cluster_lookup: dict[str, int],
) -> dict[tuple[str, str], PreparedEstimator]:
    estimators: dict[tuple[str, str], PreparedEstimator] = {}
    for model_name in sorted(available["model_name"].unique()):
        estimators[(model_name, "raw")] = PreparedEstimator(
            available.loc[available["model_name"].eq(model_name)],
            OUTCOMES,
            cluster_lookup,
            adjusted=False,
            weighting="equal_dataset",
        )
        estimators[(model_name, "adjusted")] = PreparedEstimator(
            designed.loc[designed["model_name"].eq(model_name)],
            OUTCOMES,
            cluster_lookup,
            adjusted=True,
            weighting="equal_dataset",
        )
    estimators[("Pooled model-item rows", "raw")] = PreparedEstimator(
        available,
        OUTCOMES,
        cluster_lookup,
        adjusted=False,
        weighting="item_weighted",
    )
    estimators[("Pooled model-item rows", "adjusted")] = PreparedEstimator(
        designed,
        OUTCOMES,
        cluster_lookup,
        adjusted=True,
        weighting="item_weighted",
    )
    return estimators


def aggregate_results(
    available: pd.DataFrame,
    designed: pd.DataFrame,
    cluster_lookup: dict[str, int],
    clusters_by_source: dict[str, np.ndarray],
    *,
    resamples: int,
    seed: int,
) -> pd.DataFrame:
    models = sorted(available["model_name"].unique())
    estimators = prepare_estimators(available, designed, cluster_lookup)
    multiplicity = np.ones(len(cluster_lookup), dtype=np.int16)
    point: dict[tuple[str, str], np.ndarray] = {}
    for stage in ("raw", "adjusted"):
        model_estimates = []
        for model_name in models:
            estimate = estimators[(model_name, stage)].estimate(multiplicity)
            point[(model_name, stage)] = estimate
            model_estimates.append(estimate)
        point[("Evaluated-model mean", stage)] = np.mean(
            model_estimates, axis=0
        )
        point[("Pooled model-item rows", stage)] = estimators[
            ("Pooled model-item rows", stage)
        ].estimate(multiplicity)

    draws = {
        key: np.full((resamples, len(OUTCOMES), 3), np.nan)
        for key in point
    }
    rng = np.random.default_rng(seed)
    for replicate in range(resamples):
        sampled = bootstrap_multiplicity(
            rng, clusters_by_source, len(cluster_lookup)
        )
        for stage in ("raw", "adjusted"):
            model_draws = []
            for model_name in models:
                estimate = estimators[(model_name, stage)].estimate(sampled)
                draws[(model_name, stage)][replicate] = estimate
                model_draws.append(estimate)
            draws[("Evaluated-model mean", stage)][replicate] = np.nanmean(
                model_draws, axis=0
            )
            draws[("Pooled model-item rows", stage)][replicate] = estimators[
                ("Pooled model-item rows", stage)
            ].estimate(sampled)

    rows: list[dict[str, object]] = []
    for (model_name, stage), estimate in point.items():
        aggregation = (
            "equal_dataset_equal_model"
            if model_name == "Evaluated-model mean"
            else (
                "item_weighted"
                if model_name == "Pooled model-item rows"
                else "equal_dataset_within_model"
            )
        )
        for outcome_index, outcome in enumerate(OUTCOMES):
            row: dict[str, object] = {
                "outcome": outcome,
                "stage": stage,
                "aggregation": aggregation,
                "model_name": model_name,
                "objective": estimate[outcome_index, 0],
                "subjective": estimate[outcome_index, 1],
                "subjective_minus_objective": estimate[outcome_index, 2],
                "bootstrap_reps": resamples,
                "bootstrap_seed": seed,
            }
            for value_index, column in enumerate(
                ("objective", "subjective", "subjective_minus_objective")
            ):
                valid_draws = draws[(model_name, stage)][
                    :, outcome_index, value_index
                ]
                valid_draws = valid_draws[np.isfinite(valid_draws)]
                low, high = percentile_interval(valid_draws)
                row[f"{column}_ci_low"] = low
                row[f"{column}_ci_high"] = high
            rows.append(row)
    return pd.DataFrame(rows)


def support_counts(
    available: pd.DataFrame,
    designed: pd.DataFrame,
) -> pd.DataFrame:
    groups = ["model_name", "dataset"]
    original = available.groupby(groups, observed=True).size().rename(
        "analysis_available"
    )
    retained = designed.groupby(groups, observed=True).size().rename(
        "common_support_retained"
    )
    counts = pd.concat([original, retained], axis=1).fillna(0).astype(int)
    counts["retention_rate"] = (
        counts["common_support_retained"] / counts["analysis_available"]
    )
    return counts.reset_index().sort_values(groups)


def weighted_covariate_means(
    frame: pd.DataFrame,
    covariates: Sequence[str],
    cluster_lookup: dict[str, int],
    *,
    adjusted: bool,
) -> tuple[np.ndarray, np.ndarray]:
    augmented = frame.copy()
    square_columns = []
    for covariate in covariates:
        column = f"__square_{covariate}"
        augmented[column] = augmented[covariate] ** 2
        square_columns.append(column)
    estimator = PreparedEstimator(
        augmented,
        [*covariates, *square_columns],
        cluster_lookup,
        adjusted=adjusted,
        weighting="equal_dataset",
    )
    moments = estimator.estimate(
        np.ones(len(cluster_lookup), dtype=np.int16)
    )
    means = moments[: len(covariates), :2]
    second = moments[len(covariates) :, :2]
    return means, np.maximum(second - means**2, 0)


def balance_diagnostics(
    available: pd.DataFrame,
    designed: pd.DataFrame,
    cluster_lookup: dict[str, int],
) -> pd.DataFrame:
    covariates = PRIMARY_DESIGN.covariates
    rows: list[dict[str, object]] = []
    for model_name in sorted(available["model_name"].unique()):
        stages = (
            (
                "raw_full",
                available.loc[available["model_name"].eq(model_name)],
                False,
            ),
            (
                "common_support_unadjusted",
                designed.loc[designed["model_name"].eq(model_name)],
                False,
            ),
            (
                "common_support_adjusted",
                designed.loc[designed["model_name"].eq(model_name)],
                True,
            ),
        )
        for stage, frame, adjusted in stages:
            means, variances = weighted_covariate_means(
                frame, covariates, cluster_lookup, adjusted=adjusted
            )
            for index, covariate in enumerate(covariates):
                pooled_sd = math.sqrt(
                    0.5 * (variances[index, 0] + variances[index, 1])
                )
                smd = (
                    (means[index, 1] - means[index, 0]) / pooled_sd
                    if pooled_sd > 0
                    else np.nan
                )
                rows.append(
                    {
                        "model_name": model_name,
                        "stage": stage,
                        "covariate": covariate,
                        "objective_mean": means[index, 0],
                        "subjective_mean": means[index, 1],
                        "standardized_mean_difference": smd,
                    }
                )
    return pd.DataFrame(rows)


def sensitivity_results(
    available: pd.DataFrame,
    cluster_lookup: dict[str, int],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    result_rows: list[dict[str, object]] = []
    support_rows: list[dict[str, object]] = []
    multiplicity = np.ones(len(cluster_lookup), dtype=np.int16)
    models = sorted(available["model_name"].unique())
    for design in SENSITIVITY_DESIGNS:
        designed, _ = build_common_support(available, design)
        estimates = []
        for model_name in models:
            model_frame = designed.loc[
                designed["model_name"].eq(model_name)
            ]
            estimator = PreparedEstimator(
                model_frame,
                OUTCOMES,
                cluster_lookup,
                adjusted=True,
                weighting="equal_dataset",
            )
            estimate = estimator.estimate(multiplicity)
            estimates.append(estimate)
            support_rows.append(
                {
                    "design": design.name,
                    "model_name": model_name,
                    "available": int(
                        available["model_name"].eq(model_name).sum()
                    ),
                    "retained": len(model_frame),
                    "retention_rate": len(model_frame)
                    / int(available["model_name"].eq(model_name).sum()),
                }
            )
            for index, outcome in enumerate(OUTCOMES):
                result_rows.append(
                    {
                        "design": design.name,
                        "model_name": model_name,
                        "outcome": outcome,
                        "objective": estimate[index, 0],
                        "subjective": estimate[index, 1],
                        "subjective_minus_objective": estimate[index, 2],
                    }
                )
        evaluated_mean = np.mean(estimates, axis=0)
        for index, outcome in enumerate(OUTCOMES):
            result_rows.append(
                {
                    "design": design.name,
                    "model_name": "Evaluated-model mean",
                    "outcome": outcome,
                    "objective": evaluated_mean[index, 0],
                    "subjective": evaluated_mean[index, 1],
                    "subjective_minus_objective": evaluated_mean[index, 2],
                }
            )
    return pd.DataFrame(result_rows), pd.DataFrame(support_rows)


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
    input_path = (
        args.input_path.expanduser().resolve()
        if args.input_path
        else root
        / "results"
        / "experiment2_aggregation"
        / "exp2_item_metrics.parquet"
    )
    output_dir = (
        args.output_dir.expanduser().resolve()
        if args.output_dir
        else root / "results" / "experiment2_base_state_balance"
    )
    items = prepare_items(input_path)
    designed, standardization = build_common_support(
        items, PRIMARY_DESIGN
    )
    cluster_lookup, clusters_by_source = cluster_structure(items)
    results = aggregate_results(
        items,
        designed,
        cluster_lookup,
        clusters_by_source,
        resamples=args.bootstrap_reps,
        seed=args.seed,
    )
    support = support_counts(items, designed)
    diagnostics = balance_diagnostics(items, designed, cluster_lookup)
    sensitivity, sensitivity_support = sensitivity_results(
        items, cluster_lookup
    )
    outputs = {
        "results": output_dir / "exp2_base_state_balanced_results.csv",
        "support": output_dir / "exp2_balance_support.csv",
        "standardization": output_dir / "exp2_balance_standardization.csv",
        "diagnostics": output_dir / "exp2_balance_diagnostics.csv",
        "sensitivity": output_dir / "exp2_balance_sensitivity.csv",
        "sensitivity_support": (
            output_dir / "exp2_balance_sensitivity_support.csv"
        ),
    }
    ensure_writable(list(outputs.values()), args.overwrite)
    output_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(outputs["results"], index=False)
    support.to_csv(outputs["support"], index=False)
    standardization.to_csv(outputs["standardization"], index=False)
    diagnostics.to_csv(outputs["diagnostics"], index=False)
    sensitivity.to_csv(outputs["sensitivity"], index=False)
    sensitivity_support.to_csv(outputs["sensitivity_support"], index=False)
    print(
        f"[SAVED] {output_dir} available={len(items)} "
        f"retained={len(designed)}"
    )


if __name__ == "__main__":
    main()
