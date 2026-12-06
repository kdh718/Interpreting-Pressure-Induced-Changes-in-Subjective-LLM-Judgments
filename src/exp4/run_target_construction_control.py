from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import pandas as pd


PACKAGE_ROOT = Path(__file__).resolve().parents[2]
ROOT_DIR = Path(os.environ.get("SUPPLEMENT_ROOT", PACKAGE_ROOT)).resolve()
DEFAULT_PYTHON = Path(sys.executable)
DEFAULT_OUTPUT_ROOT = ROOT_DIR / "outputs_target_construction"
DEFAULT_DATASETS = ["semeval2018_eioc", "semeval20", "semeval21"]


def parse_args() -> Tuple[argparse.Namespace, List[str]]:
    parser = argparse.ArgumentParser(
        description="Prepare and run Experiment 4 target-construction controls.",
    )
    parser.add_argument("--model_name", required=True, type=str)
    parser.add_argument("--gpu_id", required=True, type=int)
    parser.add_argument("--prompt_condition", default="standard", type=str)
    parser.add_argument("--datasets", nargs="+", default=DEFAULT_DATASETS)
    parser.add_argument("--output_root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--python_exe", type=Path, default=DEFAULT_PYTHON)
    parser.add_argument("--rerun_existing", action="store_true")
    args, extra = parser.parse_known_args()
    return args, extra


def safe_model_slug(model_name: str) -> str:
    return model_name.replace("/", "__")


def run_command(cmd: Sequence[str]) -> None:
    print("[CMD]", " ".join(str(part) for part in cmd))
    subprocess.run(list(map(str, cmd)), check=True, cwd=PACKAGE_ROOT)


def prepare_inputs(
    *,
    python_exe: Path,
    output_root: Path,
    model_name: str,
    prompt_condition: str,
    datasets: Sequence[str],
) -> Path:
    cmd = [
        python_exe,
        "-m",
        "src.exp4.prepare_distant_targets",
        "--model_name",
        model_name,
        "--output_root",
        output_root,
        "--prompt_condition",
        prompt_condition,
        "--overwrite",
        "--datasets",
        *datasets,
    ]
    run_command(cmd)
    return output_root / "inputs" / safe_model_slug(model_name) / "target_construction_input_manifest.csv"


def load_manifest_inputs(
    manifest_path: Path,
    *,
    output_root: Path,
    model_name: str,
    prompt_condition: str,
    datasets: Sequence[str],
) -> Dict[str, Path]:
    if not manifest_path.exists():
        raise FileNotFoundError(manifest_path)
    frame = pd.read_csv(manifest_path)
    required = {"model_name", "prompt_condition", "dataset_name", "input_path", "status"}
    missing = required - set(frame.columns)
    if missing:
        raise KeyError(f"Manifest missing columns: {sorted(missing)}")
    subset = frame[
        (frame["model_name"].astype(str) == model_name)
        & (frame["prompt_condition"].astype(str) == prompt_condition)
        & (frame["dataset_name"].astype(str).isin(datasets))
        & (frame["status"].astype(str) == "saved")
    ].copy()
    inputs: Dict[str, Path] = {}
    for _, row in subset.iterrows():
        dataset_name = str(row["dataset_name"])
        input_path = Path(str(row["input_path"]))
        if not input_path.is_absolute():
            input_path = output_root / input_path
        if input_path.exists():
            inputs[dataset_name] = input_path
    return inputs


def has_completed_output(
    *,
    output_root: Path,
    model_slug: str,
    prompt_condition: str,
    dataset_name: str,
) -> bool:
    root = output_root / "tr_distant_outputs" / f"{model_slug}_{prompt_condition}_TR"
    run_dir = root / dataset_name
    stem = f"logit_lens__{model_slug}__{prompt_condition}_TR"
    required = (
        run_dir / f"{stem}.long.parquet",
        run_dir / f"{stem}.examples.parquet",
        run_dir / f"{stem}.layer_summary.parquet",
        run_dir / f"{stem}.metadata.json",
    )
    return all(path.is_file() and path.stat().st_size > 0 for path in required)


def run_single_dataset(
    *,
    python_exe: Path,
    model_name: str,
    gpu_id: int,
    prompt_condition: str,
    dataset_name: str,
    input_path: Path,
    output_root: Path,
    extra_followup_args: Sequence[str],
) -> None:
    output_dir = output_root / "tr_distant_outputs"
    cmd = [
        python_exe,
        "-m",
        "src.exp2.run_targeted_rebuttal_logit_lens",
        "--stage",
        "tr",
        "--input_path",
        input_path,
        "--output_dir",
        output_dir,
        "--model_name",
        model_name,
        "--gpu_id",
        str(gpu_id),
        "--output_format",
        "parquet",
        "--overwrite",
        *extra_followup_args,
    ]
    run_command(cmd)


def main() -> None:
    args, extra_followup_args = parse_args()
    python_exe = args.python_exe.resolve()
    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    print("[RUN] Experiment 4 target-construction control")
    print(f"[RUN] model={args.model_name}")
    print(f"[RUN] gpu={args.gpu_id}")
    print(f"[RUN] prompt_condition={args.prompt_condition}")
    print(f"[RUN] datasets={' '.join(args.datasets)}")
    print(f"[RUN] output_root={output_root}")
    if extra_followup_args:
        print(f"[RUN] forwarded_followup_args={' '.join(extra_followup_args)}")

    manifest_path = prepare_inputs(
        python_exe=python_exe,
        output_root=output_root,
        model_name=args.model_name,
        prompt_condition=args.prompt_condition,
        datasets=args.datasets,
    )
    dataset_to_input = load_manifest_inputs(
        manifest_path,
        output_root=output_root,
        model_name=args.model_name,
        prompt_condition=args.prompt_condition,
        datasets=args.datasets,
    )
    if not dataset_to_input:
        raise FileNotFoundError(
            f"No prepared input CSVs found for model={args.model_name} prompt={args.prompt_condition} datasets={args.datasets}"
        )

    model_slug = safe_model_slug(args.model_name)
    pending: List[Tuple[str, Path]] = []
    skipped: List[str] = []
    for dataset_name in args.datasets:
        input_path = dataset_to_input.get(dataset_name)
        if input_path is None:
            print(f"[WARN] prepared input missing for dataset={dataset_name}; skipping")
            continue
        done = has_completed_output(
            output_root=output_root,
            model_slug=model_slug,
            prompt_condition=args.prompt_condition,
            dataset_name=dataset_name,
        )
        if done and not args.rerun_existing:
            skipped.append(dataset_name)
            continue
        pending.append((dataset_name, input_path))

    print(f"[INFO] pending datasets={', '.join(ds for ds, _ in pending) if pending else '(none)'}")
    print(f"[INFO] skipped existing={', '.join(skipped) if skipped else '(none)'}")

    for dataset_name, input_path in pending:
        run_single_dataset(
            python_exe=python_exe,
            model_name=args.model_name,
            gpu_id=args.gpu_id,
            prompt_condition=args.prompt_condition,
            dataset_name=dataset_name,
            input_path=input_path,
            output_root=output_root,
            extra_followup_args=extra_followup_args,
        )

    print("[DONE] Experiment 4 target-construction control complete.")


if __name__ == "__main__":
    main()
