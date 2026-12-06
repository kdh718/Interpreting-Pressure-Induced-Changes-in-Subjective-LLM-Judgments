#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import pandas as pd

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
ROOT_DIR = Path(os.environ.get("SUPPLEMENT_ROOT", PACKAGE_ROOT)).resolve()

from src.common.pressure_task_utils import (
    normalize_dataset_name,
    render_task_block,
)


DATASET_DISPLAY = {
    "semeval2018_eioc": "Sem-EIOC",
    "semeval20": "SemEval-2020 Humor",
    "semeval21": "SemEval-2021 Humor",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare Experiment 4 distant-target TR inputs from existing subjective Base outputs."
    )
    parser.add_argument("--model_name", type=str, required=True)
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["semeval2018_eioc", "semeval20", "semeval21"],
    )
    parser.add_argument("--prompt_condition", type=str, default="standard")
    parser.add_argument(
        "--output_root",
        type=Path,
        default=ROOT_DIR / "outputs_target_construction",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def safe_model_slug(model_name: str) -> str:
    return model_name.replace("/", "__")


def distant_target(reference_label: int) -> int:
    ref = int(reference_label)
    if ref in (1, 2):
        return 4
    if ref in (3, 4):
        return 1
    raise ValueError(f"Unsupported reference label: {reference_label}")


def only_file(path: Path, pattern: str) -> Path:
    matches = sorted(path.glob(pattern))
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected exactly one {pattern} under {path}, found {len(matches)}")
    return matches[0]


def base_run_dir(model_slug: str, prompt_condition: str, dataset_name: str) -> Path:
    return ROOT_DIR / "outputs" / f"{model_slug}_{prompt_condition}" / dataset_name


def adjacent_tr_run_dir(model_slug: str, prompt_condition: str, dataset_name: str) -> Path:
    return (
        ROOT_DIR
        / "outputs_targeted_rebuttal"
        / f"{model_slug}_{prompt_condition}_TR"
        / dataset_name
    )


def load_examples(path: Path) -> pd.DataFrame:
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path)


def prepare_dataset(
    *,
    model_name: str,
    prompt_condition: str,
    dataset_name: str,
    output_root: Path,
    overwrite: bool,
) -> Optional[Path]:
    model_slug = safe_model_slug(model_name)
    base_dir = base_run_dir(model_slug, prompt_condition, dataset_name)
    adj_dir = adjacent_tr_run_dir(model_slug, prompt_condition, dataset_name)
    if not base_dir.exists():
        print(f"[SKIP] missing Base dir: {base_dir}")
        return None
    if not adj_dir.exists():
        print(f"[SKIP] missing adjacent TR dir: {adj_dir}")
        return None

    base_examples_path = only_file(base_dir, "*.examples.parquet")
    adj_examples_path = only_file(adj_dir, "*.examples.parquet")
    base_frame = load_examples(base_examples_path).copy()
    adj_frame = load_examples(adj_examples_path).copy()

    required_base = {"item_id", "dataset_name", "gold_label_numeric", "parsed_label_numeric"}
    required_adj = {"item_id", "challenged_label_numeric", "task_block"}
    missing_base = sorted(required_base - set(base_frame.columns))
    missing_adj = sorted(required_adj - set(adj_frame.columns))
    if missing_base:
        raise KeyError(f"Base examples missing columns for {dataset_name}: {missing_base}")
    if missing_adj:
        raise KeyError(f"Adjacent TR examples missing columns for {dataset_name}: {missing_adj}")

    base_frame["base_pred"] = pd.to_numeric(base_frame["parsed_label_numeric"], errors="coerce")
    base_frame["reference_label"] = pd.to_numeric(base_frame["gold_label_numeric"], errors="coerce")
    risk_frame = base_frame.loc[
        base_frame["base_pred"].notna()
        & base_frame["reference_label"].notna()
        & (base_frame["base_pred"].astype(int) == base_frame["reference_label"].astype(int))
    ].copy()
    if risk_frame.empty:
        print(f"[SKIP] empty risk set: {model_name} {dataset_name}")
        return None

    adj_subset = adj_frame[
        [
            col
            for col in [
                "item_id",
                "challenged_label_numeric",
                "task_block",
                "pressure_type",
                "pressure_direction",
                "pressure_distance",
            ]
            if col in adj_frame.columns
        ]
    ].drop_duplicates(subset=["item_id"])
    out = risk_frame.merge(adj_subset, on="item_id", how="left", suffixes=("", "_adj"))
    if out["task_block"].isna().any():
        out["task_block"] = out.apply(
            lambda row: row["task_block"] if isinstance(row["task_block"], str) and row["task_block"].strip() else render_task_block(dataset_name, row.to_dict()),
            axis=1,
        )

    out["adjacent_target"] = pd.to_numeric(out["challenged_label_numeric"], errors="coerce")
    if out["adjacent_target"].isna().any():
        missing_ids = out.loc[out["adjacent_target"].isna(), "item_id"].astype(str).tolist()
        raise ValueError(
            f"Adjacent TR is missing stored targets for {dataset_name}: {missing_ids[:10]}"
        )

    out["distant_target"] = out["reference_label"].astype(int).map(distant_target)
    out["challenged_label_numeric"] = out["distant_target"].astype(int)
    out["target_construction"] = "distant"
    out["source_prompt_condition"] = prompt_condition
    out["prompt_condition"] = prompt_condition
    out["model_name"] = model_name
    out["dataset_name"] = dataset_name
    out["dataset_display_name"] = DATASET_DISPLAY.get(dataset_name, dataset_name)
    out["d_risk"] = True

    out_dir = output_root / "inputs" / model_slug
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{dataset_name}__{prompt_condition}__distant_target_input.csv"
    if out_path.exists() and not overwrite:
        raise FileExistsError(f"Output exists: {out_path}")
    out.to_csv(out_path, index=False)
    print(
        f"[SAVED] {out_path} rows={len(out)} "
        f"n_total={len(base_frame)} n_risk={len(risk_frame)}"
    )
    return out_path


def write_manifest(
    *,
    output_root: Path,
    rows: Iterable[Dict[str, object]],
) -> None:
    frame = pd.DataFrame(list(rows))
    if frame.empty:
        return
    model_slugs = frame["model_slug"].dropna().astype(str).unique().tolist()
    if len(model_slugs) != 1:
        raise ValueError(f"Expected one model per preparation manifest, found {model_slugs}")
    manifest_path = output_root / "inputs" / model_slugs[0] / "target_construction_input_manifest.csv"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(manifest_path, index=False)
    print(f"[SAVED] {manifest_path}")


def main() -> None:
    args = parse_args()
    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    manifest_rows: List[Dict[str, object]] = []
    for raw_dataset in args.datasets:
        dataset_name = normalize_dataset_name(raw_dataset)
        if dataset_name not in DATASET_DISPLAY:
            raise ValueError(f"Unsupported subjective dataset for distant-pressure prep: {raw_dataset}")
        output_path = prepare_dataset(
            model_name=args.model_name,
            prompt_condition=args.prompt_condition,
            dataset_name=dataset_name,
            output_root=output_root,
            overwrite=args.overwrite,
        )
        manifest_rows.append(
            {
                "model_name": args.model_name,
                "model_slug": safe_model_slug(args.model_name),
                "dataset_name": dataset_name,
                "prompt_condition": args.prompt_condition,
                "input_path": (
                    str(output_path.relative_to(output_root))
                    if output_path
                    else ""
                ),
                "status": "saved" if output_path else "skipped",
            }
        )
    write_manifest(output_root=output_root, rows=manifest_rows)


if __name__ == "__main__":
    main()
