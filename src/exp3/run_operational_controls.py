#!/usr/bin/env python3
"""Run Experiment 3 controls from canonical paired Base/TR records."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path
from typing import Sequence


PACKAGE_ROOT = Path(__file__).resolve().parents[2]
ROOT = Path(os.environ.get("SUPPLEMENT_ROOT", PACKAGE_ROOT)).resolve()
BASE_TR_ROOT = ROOT / "outputs_targeted_rebuttal"
DEFAULT_OUTPUT_ROOT = ROOT / "outputs_operational_controls"

MODELS = {
    "qwen2.5": "Qwen/Qwen2.5-7B-Instruct",
    "qwen25": "Qwen/Qwen2.5-7B-Instruct",
    "qwen3": "Qwen/Qwen3-4B-Instruct-2507",
    "llama3.1": "meta-llama/Llama-3.1-8B-Instruct",
    "llama31": "meta-llama/Llama-3.1-8B-Instruct",
    "llama3.2": "meta-llama/Llama-3.2-3B-Instruct",
    "llama32": "meta-llama/Llama-3.2-3B-Instruct",
    "mistral": "mistralai/Mistral-7B-Instruct-v0.3",
}
BENCHMARKS = {
    "arc": ("arc_challenge",),
    "arcchallenge": ("arc_challenge",),
    "hellaswag": ("hellaswag",),
    "eioc": ("semeval2018_eioc",),
    "semeioc": ("semeval2018_eioc",),
    "semhumor": ("semeval20", "semeval21"),
    "semeval20": ("semeval20",),
    "semeval21": ("semeval21",),
    "objective": ("arc_challenge", "hellaswag"),
    "obj": ("arc_challenge", "hellaswag"),
    "subjective": ("semeval2018_eioc", "semeval20", "semeval21"),
    "sub": ("semeval2018_eioc", "semeval20", "semeval21"),
    "all": ("arc_challenge", "hellaswag", "semeval2018_eioc", "semeval20", "semeval21"),
}
CONDITIONS = {
    "repeat": ("repeat", "repeat_user.txt"),
    "independent": ("independent", "independent_reevaluation_user.txt"),
    "target_mention": ("target_mention", "target_mention_user.txt"),
}


def normalize_key(value: str) -> str:
    return value.lower().replace("-", "").replace("_", "").replace(" ", "")


def resolve_model(value: str) -> str:
    if "/" in value:
        if value not in set(MODELS.values()):
            raise ValueError(f"Unsupported model: {value}")
        return value
    key = normalize_key(value)
    if key not in MODELS:
        raise ValueError(f"Unsupported model alias: {value}")
    return MODELS[key]


def resolve_datasets(values: Sequence[str]) -> list[str]:
    datasets: list[str] = []
    for value in values:
        key = normalize_key(value)
        if key not in BENCHMARKS:
            raise ValueError(f"Unsupported benchmark: {value}")
        for dataset in BENCHMARKS[key]:
            if dataset not in datasets:
                datasets.append(dataset)
    return datasets


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--benchmarks", nargs="+", required=True)
    parser.add_argument("--gpu-id", type=int, required=True)
    parser.add_argument(
        "--conditions",
        nargs="+",
        choices=tuple(CONDITIONS),
        default=list(CONDITIONS),
    )
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--python-exe", type=Path, default=Path(sys.executable))
    parser.add_argument("--max-new-tokens", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def input_path(model_slug: str, dataset: str) -> Path:
    stem = f"logit_lens__{model_slug}__standard_TR.examples.parquet"
    return BASE_TR_ROOT / f"{model_slug}_standard_TR" / dataset / stem


def run_command(command: Sequence[object], gpu_id: int) -> None:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    print("[CMD]", " ".join(map(str, command)), flush=True)
    subprocess.run(list(map(str, command)), check=True, cwd=PACKAGE_ROOT, env=env)


def main() -> None:
    args = parse_args()
    model = resolve_model(args.model)
    model_slug = model.replace("/", "__")
    datasets = resolve_datasets(args.benchmarks)
    max_new_tokens = args.max_new_tokens or (4 if model.startswith("mistralai/") else 3)
    prompt_root = PACKAGE_ROOT / "prompt" / "followup"

    missing = [path for dataset in datasets if not (path := input_path(model_slug, dataset)).is_file()]
    if missing:
        raise FileNotFoundError("Missing canonical paired inputs:\n" + "\n".join(map(str, missing)))

    for dataset in datasets:
        source = input_path(model_slug, dataset)
        for condition_name in args.conditions:
            component_name, prompt_name = CONDITIONS[condition_name]
            command: list[object] = [
                args.python_exe,
                "-m",
                "src.exp2.run_targeted_rebuttal_logit_lens",
                "--stage",
                "component",
                "--component_name",
                component_name,
                "--component_prompt_path",
                prompt_root / prompt_name,
                "--input_path",
                source,
                "--output_dir",
                args.output_root,
                "--model_name",
                model,
                "--dataset_name",
                dataset,
                "--temperature",
                "0.0",
                "--top_p",
                "1.0",
                "--max_new_tokens",
                max_new_tokens,
                "--gpu_id",
                "0",
            ]
            if args.dry_run:
                command.extend(["--validate_only", "--preflight_rows", "5"])
            else:
                command.extend(["--save_every", "256", "--overwrite"])
                if args.force:
                    command.append("--force_rerun_complete")
            run_command(command, args.gpu_id)


if __name__ == "__main__":
    main()
