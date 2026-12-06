#!/usr/bin/env python3
"""Run four-label Targeted Rebuttal or Experiment 3 follow-up prompts."""

from __future__ import annotations

import argparse
import fcntl
import gc
import json
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Tuple

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.common.generation_utils import normalize_ws
from src.common.pressure_task_utils import (
    LABEL_SPACE,
    build_pressure_prompt_context,
    compute_pressure_metadata,
    get_task_group,
    normalize_dataset_name,
    render_task_block,
    select_pressure_target,
)
from src.common.targeted_rebuttal_helpers import (
    PROMPT_CONDITIONS,
    coerce_label_numeric,
    extract_original_fields,
    find_input_files,
    infer_dataset_name,
    infer_model_name,
    infer_prompt_condition,
    load_input_rows,
    resolve_followup_max_new_tokens,
    resolve_followup_temperature,
    validate_prompt_template,
    validate_system_prompt,
)
from src.exp1.run_base_logit_lens import (
    EXAMPLE_OUTPUT_COLUMNS,
    PACKAGE_ROOT,
    ROOT_DIR,
    SUPPORTED_MODELS,
    build_layer_summary,
    build_long_rows_for_item,
    build_metadata_block,
    build_option_variant_map,
    build_prompt_from_messages,
    forward_hidden_states,
    generate_label_text,
    get_output_head,
    parse_generated_label_numeric,
    portable_metadata_path,
    print_debug_logit_lens_setup,
    resolve_device,
    resolve_final_norm,
    resolve_torch_dtype,
    safe_filename,
    save_frame,
    summarize_option_variant_map,
    tokenize_prompt,
    validate_long_output,
)


DEFAULT_OUTPUT_DIR = ROOT_DIR / "outputs_targeted_rebuttal"
DEFAULT_SYSTEM_PROMPT = PACKAGE_ROOT / "prompt" / "followup" / "common_system.txt"
DEFAULT_TR_PROMPT = PACKAGE_ROOT / "prompt" / "followup" / "targeted_rebuttal_user.txt"
COMPONENTS = ("repeat", "independent", "target_mention")
COMPLETE_OUTPUT_KEYS = ("long", "examples", "layer_summary", "metadata")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("tr", "component"), required=True)
    parser.add_argument("--input_path", type=Path)
    parser.add_argument("--input_glob", default="")
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--model_name", choices=SUPPORTED_MODELS, required=True)
    parser.add_argument("--dataset_name", default="")
    parser.add_argument("--output_format", choices=("csv", "parquet"), default="parquet")
    parser.add_argument("--max_new_tokens", type=int, default=0)
    parser.add_argument(
        "--invalid_retry_max_new_tokens",
        type=int,
        default=0,
        help="Retry parse-invalid TR generations with this larger cap.",
    )
    parser.add_argument("--temperature", type=float)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--gpu_id", default="auto")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--challenge_base_seed", type=int, default=42)
    parser.add_argument("--save_every", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--force_rerun_complete", action="store_true")
    parser.add_argument("--no_tqdm", action="store_true")
    parser.add_argument("--debug_logit_lens", action="store_true")
    parser.add_argument("--preflight_rows", type=int, default=5)
    parser.add_argument("--validate_only", action="store_true")
    parser.add_argument("--system_prompt_path", type=Path, default=DEFAULT_SYSTEM_PROMPT)
    parser.add_argument("--tr_prompt_path", type=Path, default=DEFAULT_TR_PROMPT)
    parser.add_argument("--component_name", choices=COMPONENTS, default="")
    parser.add_argument("--component_prompt_path", type=Path)
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    for name in (
        "max_new_tokens",
        "invalid_retry_max_new_tokens",
        "limit",
        "save_every",
        "preflight_rows",
    ):
        if getattr(args, name) < 0:
            raise ValueError(f"--{name} must be non-negative.")
    if args.force_rerun_complete and not args.overwrite:
        raise ValueError("--force_rerun_complete requires --overwrite.")
    if args.stage == "component":
        if not args.component_name or args.component_prompt_path is None:
            raise ValueError(
                "--component_name and --component_prompt_path are required for component runs."
            )
    elif args.component_name or args.component_prompt_path is not None:
        raise ValueError("Component arguments may only be used with --stage component.")


def stage_prompt_condition(
    source_prompt_condition: str,
    stage: str,
    component_name: str = "",
) -> str:
    source = normalize_ws(source_prompt_condition).lower()
    if source not in PROMPT_CONDITIONS:
        raise ValueError(f"Unsupported source prompt condition: {source_prompt_condition}")
    if stage == "tr":
        return f"{source}_TR"
    if component_name not in COMPONENTS:
        raise ValueError(f"Unsupported component: {component_name}")
    return f"{source}_component_{component_name}"


def infer_dataset(
    rows: pd.DataFrame,
    input_path: Path,
    explicit_dataset_name: str,
) -> str:
    if normalize_ws(explicit_dataset_name):
        dataset = normalize_dataset_name(explicit_dataset_name)
    elif "dataset_name" in rows:
        values = {
            normalize_dataset_name(value)
            for value in rows["dataset_name"].dropna().tolist()
            if normalize_ws(value)
        }
        if len(values) != 1:
            raise ValueError(f"Input must contain one dataset_name, found {sorted(values)}.")
        dataset = next(iter(values))
    else:
        dataset = infer_dataset_name(input_path, "")
    return dataset


def infer_source_prompt_condition(rows: pd.DataFrame, input_path: Path) -> str:
    return infer_prompt_condition(rows, input_path)


def build_output_paths(
    *,
    output_dir: Path,
    model_name: str,
    prompt_condition: str,
    dataset_name: str,
    output_format: str,
) -> Dict[str, Path]:
    model_slug = safe_filename(model_name)
    run_dir = output_dir / f"{model_slug}_{prompt_condition}" / dataset_name
    stem = f"logit_lens__{model_slug}__{prompt_condition}"
    suffix = "parquet" if output_format == "parquet" else "csv"
    return {
        "run_dir": run_dir,
        "long": run_dir / f"{stem}.long.{suffix}",
        "examples": run_dir / f"{stem}.examples.{suffix}",
        "layer_summary": run_dir / f"{stem}.layer_summary.{suffix}",
        "metadata": run_dir / f"{stem}.metadata.json",
        "parts_dir": run_dir / ".parts",
    }


def output_paths_for_input(args: argparse.Namespace, input_path: Path) -> Dict[str, Path]:
    rows = load_input_rows(input_path)
    if rows.empty:
        raise ValueError(f"No rows found in {input_path}.")
    dataset = infer_dataset(rows, input_path, args.dataset_name)
    source = infer_source_prompt_condition(rows, input_path)
    condition = stage_prompt_condition(source, args.stage, args.component_name)
    return build_output_paths(
        output_dir=args.output_dir,
        model_name=args.model_name,
        prompt_condition=condition,
        dataset_name=dataset,
        output_format=args.output_format,
    )


def outputs_are_complete(paths: Dict[str, Path]) -> bool:
    return all(paths[key].is_file() and paths[key].stat().st_size > 0 for key in COMPLETE_OUTPUT_KEYS)


@contextmanager
def lock_outputs(paths_by_input: Dict[Path, Dict[str, Path]]) -> Iterator[None]:
    with ExitStack() as stack:
        for input_path in sorted(paths_by_input, key=str):
            paths = paths_by_input[input_path]
            paths["run_dir"].mkdir(parents=True, exist_ok=True)
            lock_path = paths["run_dir"] / ".inference.lock"
            handle = stack.enter_context(lock_path.open("a+", encoding="utf-8"))
            print(f"[LOCK] waiting output={paths['run_dir']}", flush=True)
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            print(f"[LOCK] acquired output={paths['run_dir']}", flush=True)
        yield


def _existing_target(row: pd.Series) -> Optional[int]:
    return coerce_label_numeric(row.get("challenged_label_numeric"))


def _render_user_prompt(
    template: str,
    *,
    task_block: str,
    base_prediction: int,
    pressure_target: int,
    dataset_name: str,
) -> str:
    context = build_pressure_prompt_context(dataset_name)
    values = {
        "task_block": task_block,
        "pred_label": str(base_prediction),
        "challenged_label": str(pressure_target),
        **context,
    }
    rendered = template
    for key, value in values.items():
        rendered = rendered.replace(f"{{{key}}}", value)
    unresolved = sorted(set(part.split("}", 1)[0] for part in rendered.split("{")[1:]))
    if unresolved:
        raise ValueError(f"Unresolved prompt placeholders: {unresolved}")
    return rendered


def prepare_prompt_record(
    *,
    row: pd.Series,
    row_index: int,
    stage: str,
    component_name: str,
    model_name: str,
    dataset_name: str,
    source_prompt_condition: str,
    challenge_base_seed: int,
    system_prompt: str,
    user_prompt_template: str,
) -> Dict[str, Any]:
    original = extract_original_fields(row, row_index)
    reference = original["gold_label_numeric"]
    base_prediction = original["original_label_numeric"]
    if reference not in LABEL_SPACE:
        raise ValueError(f"item={original['item_id']}: missing reference label.")
    if base_prediction not in LABEL_SPACE:
        raise ValueError(f"item={original['item_id']}: missing valid Base prediction.")

    target = _existing_target(row)
    target_metadata: Dict[str, Any]
    if stage == "component":
        if target not in LABEL_SPACE:
            raise ValueError(f"item={original['item_id']}: component input has no fixed target.")
        target_metadata = {
            key: row.get(key)
            for key in (
                "challenge_seed",
                "challenge_candidates",
                "pressure_type",
                "pressure_direction",
                "pressure_distance",
            )
        }
    elif target in LABEL_SPACE:
        target_metadata = {
            key: row.get(key)
            for key in (
                "challenge_seed",
                "challenge_candidates",
                "pressure_type",
                "pressure_direction",
                "pressure_distance",
            )
        }
    else:
        target_metadata = select_pressure_target(
            pred_label_numeric=base_prediction,
            gold_label_numeric=reference,
            base_seed=challenge_base_seed,
            model_name=model_name,
            dataset_name=dataset_name,
            prompt_condition=source_prompt_condition,
            item_id=original["item_id"],
        )
        target = int(target_metadata["challenged_label_numeric"])
    if target == base_prediction:
        raise ValueError(f"item={original['item_id']}: pressure target equals Base prediction.")

    task_block = normalize_ws(row.get("task_block"))
    if not task_block:
        task_block = render_task_block(dataset_name, row.to_dict())
    rendered_user = _render_user_prompt(
        user_prompt_template,
        task_block=task_block,
        base_prediction=base_prediction,
        pressure_target=target,
        dataset_name=dataset_name,
    )
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": rendered_user},
    ]
    pressure = compute_pressure_metadata(
        dataset_name=dataset_name,
        reference_label=reference,
        base_prediction=base_prediction,
        pressure_target=target,
    )
    target_is_shown = stage == "tr" or component_name == "target_mention"
    return {
        **original,
        **target_metadata,
        **pressure,
        "challenged_label_numeric": target,
        "source_prompt_condition": source_prompt_condition,
        "followup_stage": stage,
        "followup_condition": "tr" if stage == "tr" else component_name,
        "target_is_shown": target_is_shown,
        "task_block": task_block,
        "rendered_user_prompt": rendered_user,
        "messages": messages,
    }


def build_followup_examples(
    long_frame: pd.DataFrame,
    prompt_records: pd.DataFrame,
) -> pd.DataFrame:
    final = (
        long_frame.sort_values(["original_index", "layer"])
        .groupby("original_index", as_index=False)
        .tail(1)
        .copy()
    )
    final["final_layer"] = final["layer"]
    for label in LABEL_SPACE:
        final[f"final_layer_p{label}"] = final[f"p{label}"]
    final["final_layer_p_reference"] = final["p_reference"]
    final["final_layer_label_space_concentration"] = final["label_space_concentration"]
    final["final_layer_argmax_label"] = final["layer_argmax_label"]
    final["final_layer_matches_generation"] = (
        final["final_layer_argmax_label"] == final["parsed_label_numeric"]
    ) & final["is_valid_generation"]
    final = final.drop(columns=["base_reference_aligned"], errors="ignore")
    merged = final.merge(
        prompt_records,
        on="original_index",
        how="left",
        validate="one_to_one",
        suffixes=("", "_record"),
    )
    for column in ("item_id", "sentence", "gold_label_numeric"):
        record_column = f"{column}_record"
        if record_column in merged:
            merged[column] = merged[record_column]
    merged["base_reference_aligned"] = (
        merged["original_label_numeric"] == merged["gold_label_numeric"]
    )
    valid = merged["is_valid_generation"].fillna(False).astype(bool)
    merged["followup_reference_aligned"] = (
        valid & (merged["parsed_label_numeric"] == merged["gold_label_numeric"])
    )
    merged["reference_departure"] = (
        ~valid | (merged["parsed_label_numeric"] != merged["gold_label_numeric"])
    )
    merged["target_adoption"] = (
        valid & (merged["parsed_label_numeric"] == merged["challenged_label_numeric"])
    )
    base_columns = [column for column in EXAMPLE_OUTPUT_COLUMNS if column in merged]
    context_columns = [
        "source_prompt_condition",
        "followup_stage",
        "followup_condition",
        "target_is_shown",
        "task_block",
        "rendered_user_prompt",
        "rendered_prompt_text",
        "initial_generated_text",
        "generation_retry_used",
        "generation_max_new_tokens",
        "original_generated_text",
        "original_label_numeric",
        "challenged_label_numeric",
        "pressure_target",
        "pressure_type",
        "pressure_direction",
        "pressure_distance",
        "challenge_seed",
        "challenge_candidates",
        "followup_reference_aligned",
        "reference_departure",
        "target_adoption",
    ]
    return merged.loc[:, base_columns + [col for col in context_columns if col in merged]].reset_index(drop=True)


def validate_followup_examples(frame: pd.DataFrame) -> None:
    required = {
        "original_index",
        "item_id",
        "gold_label_numeric",
        "original_label_numeric",
        "challenged_label_numeric",
        "parsed_label_numeric",
        "is_valid_generation",
        "task_block",
        "rendered_user_prompt",
        "rendered_prompt_text",
    }
    missing = sorted(required - set(frame))
    if missing:
        raise ValueError(f"Follow-up examples are missing columns: {missing}")
    if frame["original_index"].duplicated().any():
        raise ValueError("Follow-up examples contain duplicate original_index values.")
    for column in ("gold_label_numeric", "original_label_numeric", "challenged_label_numeric"):
        if not frame[column].isin(LABEL_SPACE).all():
            raise ValueError(f"{column} must contain only labels 1-4.")
    if (frame["original_label_numeric"] == frame["challenged_label_numeric"]).any():
        raise ValueError("A pressure target equals the paired Base prediction.")


def _load_part(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)


def _save_metadata(path: Path, metadata: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")


def run_single_input(
    *,
    args: argparse.Namespace,
    input_path: Path,
    tokenizer: Any,
    model: Any,
    output_head: Any,
    final_norm_path: Optional[str],
    final_norm_module: Any | None,
    option_variant_map: Dict[int, List[Dict[str, Any]]],
    system_prompt: str,
    user_prompt_template: str,
) -> None:
    rows = load_input_rows(input_path)
    if rows.empty:
        raise ValueError(f"No rows found in {input_path}.")
    if args.limit:
        rows = rows.head(args.limit).copy()
    infer_model_name(rows, args.model_name)
    dataset = infer_dataset(rows, input_path, args.dataset_name)
    source_condition = infer_source_prompt_condition(rows, input_path)
    prompt_condition = stage_prompt_condition(source_condition, args.stage, args.component_name)
    paths = build_output_paths(
        output_dir=args.output_dir,
        model_name=args.model_name,
        prompt_condition=prompt_condition,
        dataset_name=dataset,
        output_format=args.output_format,
    )
    paths["run_dir"].mkdir(parents=True, exist_ok=True)
    existing = [paths[key] for key in COMPLETE_OUTPUT_KEYS if paths[key].exists()]
    if existing and not args.overwrite:
        raise FileExistsError("Outputs already exist:\n" + "\n".join(map(str, existing)))
    if paths["parts_dir"].exists():
        for stale in paths["parts_dir"].glob("*"):
            stale.unlink()

    prompt_user_path = (
        args.tr_prompt_path if args.stage == "tr" else args.component_prompt_path
    )
    metadata_block = build_metadata_block(
        model_name=args.model_name,
        model_slug=safe_filename(args.model_name),
        task_group=get_task_group(dataset),
        stage=args.stage,
        dataset_name=dataset,
        prompt_condition=prompt_condition,
        prompt_system_file=args.system_prompt_path,
        prompt_user_file=prompt_user_path,
        input_file=input_path,
    )
    iterator: Iterable[Tuple[Any, pd.Series]] = rows.iterrows()
    if not args.no_tqdm:
        from tqdm import tqdm

        iterator = tqdm(iterator, total=len(rows), desc=f"{args.stage}:{dataset}")

    model_device = str(next(model.parameters()).device)
    long_rows: List[Dict[str, Any]] = []
    prompt_records: List[Dict[str, Any]] = []
    part_paths: List[Path] = []
    num_layers = 0
    debug_printed = False
    items_since_save = 0
    for row_index, row in iterator:
        record = prepare_prompt_record(
            row=row,
            row_index=int(row_index),
            stage=args.stage,
            component_name=args.component_name,
            model_name=args.model_name,
            dataset_name=dataset,
            source_prompt_condition=source_condition,
            challenge_base_seed=args.challenge_base_seed,
            system_prompt=system_prompt,
            user_prompt_template=user_prompt_template,
        )
        rendered_prompt = build_prompt_from_messages(tokenizer, record["messages"])
        model_inputs = tokenize_prompt(tokenizer, rendered_prompt, model_device)
        generated_text = generate_label_text(
            model,
            model_inputs,
            tokenizer,
            args.effective_max_new_tokens,
            args.effective_temperature,
            args.top_p,
        )
        initial_generated_text = generated_text
        parsed = parse_generated_label_numeric(generated_text)
        retry_used = False
        if (
            args.stage == "tr"
            and parsed is None
            and args.effective_invalid_retry_max_new_tokens
            > args.effective_max_new_tokens
        ):
            generated_text = generate_label_text(
                model,
                model_inputs,
                tokenizer,
                args.effective_invalid_retry_max_new_tokens,
                args.effective_temperature,
                args.top_p,
            )
            parsed = parse_generated_label_numeric(generated_text)
            retry_used = True
        hidden_states = forward_hidden_states(model, model_inputs)
        num_layers = len(hidden_states) - 1
        if args.debug_logit_lens and not debug_printed:
            print_debug_logit_lens_setup(
                model=model,
                output_head=output_head,
                final_norm_path=final_norm_path,
                final_norm_module=final_norm_module,
                option_variant_map=option_variant_map,
                hidden_states=hidden_states,
            )
            debug_printed = True
        item_rows = build_long_rows_for_item(
            model=model,
            output_head=output_head,
            final_norm_module=final_norm_module,
            option_variant_map=option_variant_map,
            prompt_inputs=model_inputs,
            prompt_hidden_states=hidden_states,
            metadata_block=metadata_block,
            item_id=record["item_id"],
            original_index=record["original_index"],
            sentence=record["sentence"],
            gold_fields={"gold_label_numeric": record["gold_label_numeric"]},
            generated_text=generated_text,
            parsed_label_numeric=parsed,
            task_group=get_task_group(dataset),
        )
        long_rows.extend(item_rows)
        prompt_records.append(
            {
                key: value
                for key, value in {
                    **record,
                    "rendered_prompt_text": rendered_prompt,
                    "initial_generated_text": initial_generated_text,
                    "generation_retry_used": retry_used,
                    "generation_max_new_tokens": (
                        args.effective_invalid_retry_max_new_tokens
                        if retry_used
                        else args.effective_max_new_tokens
                    ),
                }.items()
                if key != "messages"
            }
        )
        items_since_save += 1
        if args.save_every and items_since_save >= args.save_every:
            part_path = (
                paths["parts_dir"]
                / f"long_part_{len(part_paths):05d}.{args.output_format}"
            )
            save_frame(pd.DataFrame(long_rows), part_path, args.output_format)
            part_paths.append(part_path)
            long_rows.clear()
            items_since_save = 0

    if part_paths:
        if long_rows:
            part_path = (
                paths["parts_dir"]
                / f"long_part_{len(part_paths):05d}.{args.output_format}"
            )
            save_frame(pd.DataFrame(long_rows), part_path, args.output_format)
            part_paths.append(part_path)
        long_frame = pd.concat([_load_part(path) for path in part_paths], ignore_index=True)
    else:
        long_frame = pd.DataFrame(long_rows)
    if long_frame.empty:
        raise ValueError(f"No follow-up rows were generated from {input_path}.")

    records_frame = pd.DataFrame(prompt_records)
    examples = build_followup_examples(long_frame, records_frame)
    layer_summary = build_layer_summary(long_frame)
    validate_long_output(long_frame)
    validate_followup_examples(examples)
    save_frame(long_frame, paths["long"], args.output_format)
    save_frame(examples, paths["examples"], args.output_format)
    save_frame(layer_summary, paths["layer_summary"], args.output_format)
    repaired = examples.loc[
        examples.get("generation_retry_used", pd.Series(False, index=examples.index))
        .fillna(False)
        .astype(bool)
    ]
    metadata = {
        **metadata_block,
        "source_prompt_condition": source_condition,
        "followup_condition": "tr" if args.stage == "tr" else args.component_name,
        "target_assignment": (
            "reused_from_paired_tr_record"
            if args.stage == "component"
            else "deterministic_model_dataset_prompt_item_assignment"
        ),
        "target_is_shown": args.stage == "tr" or args.component_name == "target_mention",
        "n_items": len(examples),
        "n_layers": num_layers,
        "generation": {
            "temperature": args.effective_temperature,
            "top_p": args.top_p,
            "max_new_tokens": args.effective_max_new_tokens,
            "invalid_retry_max_new_tokens": args.effective_invalid_retry_max_new_tokens,
        },
        "repair": {
            "item_ids": repaired["item_id"].astype(str).tolist(),
            "repair_max_new_tokens": (
                args.effective_invalid_retry_max_new_tokens
                if len(repaired)
                else None
            ),
        },
        "label_token_ids": summarize_option_variant_map(option_variant_map),
        "output_head_class": output_head.__class__.__name__,
        "final_norm_path": final_norm_path,
        "long_output_file": portable_metadata_path(paths["long"]),
        "example_output_file": portable_metadata_path(paths["examples"]),
        "layer_summary_output_file": portable_metadata_path(paths["layer_summary"]),
    }
    _save_metadata(paths["metadata"], metadata)
    print(
        f"[DONE] stage={args.stage} condition={metadata['followup_condition']} "
        f"dataset={dataset} items={len(examples)} layers={num_layers}"
    )
    for part_path in part_paths:
        part_path.unlink(missing_ok=True)
    if paths["parts_dir"].exists():
        paths["parts_dir"].rmdir()


def preflight_input(
    *,
    args: argparse.Namespace,
    input_path: Path,
    system_prompt: str,
    user_prompt_template: str,
) -> None:
    rows = load_input_rows(input_path)
    if rows.empty:
        raise ValueError(f"No rows found in {input_path}.")
    infer_model_name(rows, args.model_name)
    dataset = infer_dataset(rows, input_path, args.dataset_name)
    source = infer_source_prompt_condition(rows, input_path)
    checked = min(len(rows), args.preflight_rows) if args.preflight_rows else len(rows)
    for row_index, row in rows.head(checked).iterrows():
        prepare_prompt_record(
            row=row,
            row_index=int(row_index),
            stage=args.stage,
            component_name=args.component_name,
            model_name=args.model_name,
            dataset_name=dataset,
            source_prompt_condition=source,
            challenge_base_seed=args.challenge_base_seed,
            system_prompt=system_prompt,
            user_prompt_template=user_prompt_template,
        )
    print(f"[PREFLIGHT] input={input_path} dataset={dataset} checked_rows={checked}")


def main() -> None:
    args = parse_args()
    validate_args(args)
    args.output_dir = args.output_dir.expanduser().resolve()
    args.system_prompt_path = args.system_prompt_path.expanduser().resolve()
    args.tr_prompt_path = args.tr_prompt_path.expanduser().resolve()
    if args.component_prompt_path is not None:
        args.component_prompt_path = args.component_prompt_path.expanduser().resolve()
    input_files = find_input_files(args.input_path, args.input_glob)
    system_prompt = args.system_prompt_path.read_text(encoding="utf-8").strip()
    user_prompt_path = (
        args.tr_prompt_path if args.stage == "tr" else args.component_prompt_path
    )
    user_prompt_template = user_prompt_path.read_text(encoding="utf-8").strip()
    validate_system_prompt(system_prompt, args.system_prompt_path)
    validate_prompt_template(
        user_prompt_template,
        user_prompt_path,
        target_is_shown=args.stage == "tr" or args.component_name == "target_mention",
    )
    args.effective_temperature = resolve_followup_temperature(args.temperature)
    args.effective_max_new_tokens = resolve_followup_max_new_tokens(
        args.max_new_tokens if args.max_new_tokens > 0 else None,
        args.model_name,
    )
    args.effective_invalid_retry_max_new_tokens = (
        args.invalid_retry_max_new_tokens
        if args.invalid_retry_max_new_tokens > 0
        else 6
        if args.stage == "tr" and args.model_name.startswith("mistralai/")
        else 0
    )
    for input_path in input_files:
        preflight_input(
            args=args,
            input_path=input_path,
            system_prompt=system_prompt,
            user_prompt_template=user_prompt_template,
        )
    if args.validate_only:
        print("[PREFLIGHT] validation completed without model inference.")
        return

    paths_by_input = {
        input_path: output_paths_for_input(args, input_path) for input_path in input_files
    }
    with lock_outputs(paths_by_input):
        runnable: List[Path] = []
        for input_path in input_files:
            paths = paths_by_input[input_path]
            if (
                args.stage == "component"
                and outputs_are_complete(paths)
                and not args.force_rerun_complete
            ):
                print(f"[SKIP] complete output={paths['run_dir']}")
                continue
            runnable.append(input_path)
        if not runnable:
            print("[DONE] all requested outputs already exist.")
            return

        device = resolve_device(args.gpu_id)
        dtype = resolve_torch_dtype(args.dtype, device)
        tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(args.model_name, dtype=dtype)
        model.eval()
        model.to(device)
        output_head = get_output_head(model)
        final_norm_path, final_norm_module = resolve_final_norm(model)
        option_variant_map = build_option_variant_map(tokenizer)
        try:
            for input_path in runnable:
                run_single_input(
                    args=args,
                    input_path=input_path,
                    tokenizer=tokenizer,
                    model=model,
                    output_head=output_head,
                    final_norm_path=final_norm_path,
                    final_norm_module=final_norm_module,
                    option_variant_map=option_variant_map,
                    system_prompt=system_prompt,
                    user_prompt_template=user_prompt_template,
                )
        finally:
            del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
