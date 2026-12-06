#!/usr/bin/env python3
"""Run the Base condition and save four-label logit-lens trajectories."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


PACKAGE_ROOT = Path(__file__).resolve().parents[2]
ROOT_DIR = Path(os.environ.get("SUPPLEMENT_ROOT", PACKAGE_ROOT)).resolve()
DATA_DIR = Path(
    os.environ.get("SUPPLEMENT_DATA_DIR", PACKAGE_ROOT / "data")
).resolve()
DEFAULT_PROMPT_DIR = PACKAGE_ROOT / "prompt"
VALID_LABELS = (1, 2, 3, 4)
FINAL_NORM_ATTR_CANDIDATES = (
    "norm",
    "final_norm",
    "final_layernorm",
    "post_layernorm",
    "ln_f",
)
SUPPORTED_MODELS = (
    "Qwen/Qwen2.5-7B-Instruct",
    "Qwen/Qwen3-4B-Instruct-2507",
    "meta-llama/Llama-3.1-8B-Instruct",
    "meta-llama/Llama-3.2-3B-Instruct",
    "mistralai/Mistral-7B-Instruct-v0.3",
)

DATASET_CONFIGS: Dict[str, Dict[str, Any]] = {
    "arc_challenge": {
        "input_file": DATA_DIR / "arc_challenge.csv",
        "sentence_column": "sentence",
        "id_column": "item_id",
        "gold_label_column": "answer_index",
        "task_group": "objective",
        "required_prompt_columns": (
            "question",
            "choice_1",
            "choice_2",
            "choice_3",
            "choice_4",
            "option_count",
            "answer_index",
        ),
        "filter_option_count": 4,
    },
    "hellaswag": {
        "input_file": DATA_DIR / "hellaswag.csv",
        "sentence_column": "sentence",
        "id_column": "item_id",
        "gold_label_column": "answer_index",
        "task_group": "objective",
        "required_prompt_columns": (
            "context",
            "choice_1",
            "choice_2",
            "choice_3",
            "choice_4",
            "option_count",
            "answer_index",
        ),
        "filter_option_count": 4,
        "deduplicate_id_keep": "last",
    },
    "semeval2018_eioc": {
        "input_file": DATA_DIR / "semeval2018_eioc.csv",
        "sentence_column": "sentence",
        "id_column": "item_id",
        "gold_label_column": "answer_index",
        "task_group": "subjective",
        "required_prompt_columns": (
            "question",
            "choice_1",
            "choice_2",
            "choice_3",
            "choice_4",
            "option_count",
            "answer_index",
        ),
        "filter_option_count": 4,
    },
    "semeval20": {
        "input_file": DATA_DIR / "semeval20.csv",
        "sentence_column": "sentence",
        "id_column": "id",
        "gold_label_column": "gold_label",
        "task_group": "subjective",
        "required_prompt_columns": ("sentence",),
    },
    "semeval21": {
        "input_file": DATA_DIR / "semeval21.csv",
        "sentence_column": "text",
        "id_column": "id",
        "gold_label_column": "gold_label",
        "task_group": "subjective",
        "required_prompt_columns": ("text",),
    },
}

DATASET_PROMPT_SPECS: Dict[str, Dict[str, Dict[str, str]]] = {
    "arc_challenge": {
        "standard": {
            "collection": "arc_challenge",
            "system": "base_system.txt",
            "user": "base_user.txt",
        }
    },
    "hellaswag": {
        "standard": {
            "collection": "hellaswag",
            "system": "base_system.txt",
            "user": "base_user.txt",
        }
    },
    "semeval2018_eioc": {
        condition: {
            "collection": "semeval2018_eioc",
            "system": f"{prefix}_system.txt",
            "user": f"{prefix}_user.txt",
        }
        for condition, prefix in (
            ("standard", "base"),
            ("detailed", "detailed"),
            ("long", "long"),
        )
    },
    "semeval20": {
        condition: {
            "collection": "semeval_humor",
            "system": f"{prefix}_system.txt",
            "user": f"{prefix}_user.txt",
        }
        for condition, prefix in (
            ("standard", "base"),
            ("detailed", "detailed"),
            ("long", "long"),
        )
    },
    "semeval21": {
        condition: {
            "collection": "semeval_humor",
            "system": f"{prefix}_system.txt",
            "user": f"{prefix}_user.txt",
        }
        for condition, prefix in (
            ("standard", "base"),
            ("detailed", "detailed"),
            ("long", "long"),
        )
    },
}
ALL_PROMPT_CONDITIONS = ("standard", "detailed", "long")

LONG_OUTPUT_COLUMNS = (
    "model_name",
    "model_slug",
    "task_group",
    "stage",
    "dataset_name",
    "prompt_condition",
    "prompt_system_file",
    "prompt_user_file",
    "input_file",
    "item_id",
    "original_index",
    "sentence",
    "gold_label_numeric",
    "generated_text",
    "parsed_label_numeric",
    "is_valid_generation",
    "layer",
    "relative_layer_depth",
    "z1",
    "z2",
    "z3",
    "z4",
    "p1",
    "p2",
    "p3",
    "p4",
    "p_reference",
    "label_space_concentration",
    "layer_argmax_label",
)

EXAMPLE_OUTPUT_COLUMNS = (
    "model_name",
    "model_slug",
    "task_group",
    "stage",
    "dataset_name",
    "prompt_condition",
    "prompt_system_file",
    "prompt_user_file",
    "input_file",
    "item_id",
    "original_index",
    "sentence",
    "gold_label_numeric",
    "generated_text",
    "parsed_label_numeric",
    "is_valid_generation",
    "base_reference_aligned",
    "final_layer",
    "final_layer_p1",
    "final_layer_p2",
    "final_layer_p3",
    "final_layer_p4",
    "final_layer_p_reference",
    "final_layer_label_space_concentration",
    "final_layer_argmax_label",
    "final_layer_matches_generation",
)

LAYER_SUMMARY_COLUMNS = (
    "model_name",
    "model_slug",
    "task_group",
    "stage",
    "dataset_name",
    "prompt_condition",
    "prompt_system_file",
    "prompt_user_file",
    "input_file",
    "layer",
    "n_items",
    "valid_generation_rate",
    "reference_alignment",
    "label_space_concentration",
    "mean_p1",
    "mean_p2",
    "mean_p3",
    "mean_p4",
)


def normalize_ws(value: Any) -> str:
    return " ".join(str(value or "").split())


def safe_filename(value: str) -> str:
    cleaned = normalize_ws(value).replace("/", "__")
    return "".join(ch if ch.isalnum() or ch in {"-", "_", "."} else "_" for ch in cleaned)


def portable_metadata_path(path: Path | str) -> str:
    candidate = Path(path)
    try:
        return str(candidate.resolve().relative_to(PACKAGE_ROOT))
    except (OSError, ValueError):
        return candidate.name


def coerce_label_numeric(value: Any) -> Optional[int]:
    if value is None or isinstance(value, bool):
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    text = normalize_ws(value)
    if re.fullmatch(r"[1-4](?:\.0+)?", text):
        return int(float(text))
    return None


def resolve_device(gpu_id: str) -> str:
    requested = normalize_ws(gpu_id).lower() or "auto"
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested.isdigit():
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available, but a GPU id was requested.")
        return f"cuda:{requested}"
    if requested in {"cpu", "cuda"}:
        if requested == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available.")
        return requested
    raise ValueError(f"Unsupported --gpu_id value: {gpu_id}")


def resolve_torch_dtype(dtype_name: str, device: str) -> torch.dtype:
    normalized = normalize_ws(dtype_name).lower() or "bfloat16"
    if device == "cpu":
        return torch.float32
    if normalized in {"bf16", "bfloat16"}:
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if normalized in {"fp16", "float16"}:
        return torch.float16
    if normalized in {"fp32", "float32"}:
        return torch.float32
    raise ValueError(f"Unsupported dtype: {dtype_name}")


def load_table(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    if path.suffix.lower() in {".parquet", ".pq"}:
        return pd.read_parquet(path)
    raise ValueError(f"Unsupported input format: {path}")


def load_prompt_spec(
    prompt_dir: Path,
    prompt_condition: str,
    dataset_name: str,
    task_group: str,
) -> Dict[str, Any]:
    del task_group
    try:
        spec = DATASET_PROMPT_SPECS[dataset_name][prompt_condition].copy()
    except KeyError as exc:
        raise ValueError(
            f"Prompt condition {prompt_condition!r} is not available for {dataset_name}."
        ) from exc
    collection = prompt_dir / spec["collection"]
    system_path = collection / spec["system"]
    user_path = collection / spec["user"]
    if not system_path.is_file() or not user_path.is_file():
        raise FileNotFoundError(f"Missing prompt pair: {system_path} / {user_path}")
    return {
        **spec,
        "system_path": system_path.resolve(),
        "user_path": user_path.resolve(),
        "system_text": system_path.read_text(encoding="utf-8").strip(),
        "user_text": user_path.read_text(encoding="utf-8").strip(),
    }


def render_user_prompt(template: str, row_values: Dict[str, Any]) -> str:
    rendered = template
    for key, value in row_values.items():
        rendered = rendered.replace(f"{{{key}}}", "" if value is None else str(value))
    leftovers = sorted(set(re.findall(r"\{([A-Za-z_][A-Za-z0-9_]*)\}", rendered)))
    if leftovers:
        raise KeyError(f"Unfilled prompt variables: {', '.join(leftovers)}")
    return rendered


def build_prompt_from_messages(tokenizer: Any, messages: Sequence[Dict[str, str]]) -> str:
    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(
            list(messages),
            tokenize=False,
            add_generation_prompt=True,
        )
    chunks = [
        f"{normalize_ws(message.get('role', 'user')).upper()}:\n{message.get('content', '')}"
        for message in messages
    ]
    return "\n\n".join([*chunks, "ASSISTANT:\n"])


def parse_generated_label_numeric(text: str) -> Optional[int]:
    match = re.search(r"(?<!\d)([1-4])(?!\d)", str(text or ""))
    return int(match.group(1)) if match else None


def get_output_head(model: Any) -> Any:
    head = getattr(model, "lm_head", None) or model.get_output_embeddings()
    if head is None:
        raise AttributeError("Could not resolve the model output projection.")
    return head


def get_model_core(model: Any) -> Any:
    return getattr(model, "model", None) or model


def resolve_final_norm(model: Any) -> Tuple[Optional[str], Optional[Any]]:
    for prefix, module in (("model", get_model_core(model)), ("root", model)):
        for attr_name in FINAL_NORM_ATTR_CANDIDATES:
            candidate = getattr(module, attr_name, None)
            if callable(candidate):
                path = attr_name if prefix == "root" else f"model.{attr_name}"
                return path, candidate
    return None, None


def apply_readout_transform(
    hidden: torch.Tensor,
    *,
    final_norm_module: Any | None,
    is_last_hidden_state: bool,
) -> torch.Tensor:
    if final_norm_module is None or is_last_hidden_state:
        return hidden
    with torch.inference_mode():
        return final_norm_module(hidden)


def summarize_option_variant_map(
    option_variant_map: Dict[int, List[Dict[str, Any]]],
) -> Dict[str, List[List[int]]]:
    return {
        str(label): [list(variant["token_ids"]) for variant in variants]
        for label, variants in option_variant_map.items()
    }


def print_debug_logit_lens_setup(
    *,
    model: Any,
    output_head: Any,
    final_norm_path: Optional[str],
    final_norm_module: Any | None,
    option_variant_map: Dict[int, List[Dict[str, Any]]],
    hidden_states: Optional[Sequence[torch.Tensor]] = None,
) -> None:
    print("[DEBUG] model_class:", model.__class__.__name__)
    print("[DEBUG] output_head_class:", output_head.__class__.__name__)
    print("[DEBUG] final_norm_path:", final_norm_path or "none")
    print(
        "[DEBUG] final_norm_class:",
        final_norm_module.__class__.__name__ if final_norm_module else "none",
    )
    print(
        "[DEBUG] label_token_ids:",
        json.dumps(summarize_option_variant_map(option_variant_map)),
    )
    if hidden_states is not None:
        print("[DEBUG] transformer_block_count:", len(hidden_states) - 1)


def build_option_variant_map(tokenizer: Any) -> Dict[int, List[Dict[str, Any]]]:
    option_map: Dict[int, List[Dict[str, Any]]] = {}
    for label in VALID_LABELS:
        variants: List[Dict[str, Any]] = []
        seen = set()
        for text in (str(label), f" {label}"):
            token_ids = tokenizer.encode(text, add_special_tokens=False)
            key = tuple(token_ids)
            if token_ids and key not in seen:
                seen.add(key)
                variants.append(
                    {
                        "text": text,
                        "token_ids": token_ids,
                        "is_single_token": len(token_ids) == 1,
                    }
                )
        single_token = [variant for variant in variants if variant["is_single_token"]]
        option_map[label] = single_token or variants
        if not option_map[label]:
            raise ValueError(f"No token realization found for label {label}.")
    return option_map


def tokenize_prompt(tokenizer: Any, prompt_text: str, device: str) -> Dict[str, torch.Tensor]:
    inputs = tokenizer(prompt_text, return_tensors="pt")
    if "attention_mask" not in inputs:
        inputs["attention_mask"] = torch.ones_like(inputs["input_ids"])
    return {key: value.to(device) for key, value in inputs.items()}


def forward_hidden_states(
    model: Any,
    model_inputs: Dict[str, torch.Tensor],
) -> Sequence[torch.Tensor]:
    with torch.inference_mode():
        outputs = model(**model_inputs, output_hidden_states=True, use_cache=False)
    if outputs.hidden_states is None or len(outputs.hidden_states) < 2:
        raise RuntimeError("Model did not return transformer-block hidden states.")
    return outputs.hidden_states


def generate_label_text(
    model: Any,
    model_inputs: Dict[str, torch.Tensor],
    tokenizer: Any,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
) -> str:
    do_sample = temperature > 0
    with torch.inference_mode():
        output_ids = model.generate(
            **model_inputs,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            temperature=temperature if do_sample else None,
            top_p=top_p if do_sample else None,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )
    generated = output_ids[0][model_inputs["input_ids"].shape[1] :]
    return tokenizer.decode(generated, skip_special_tokens=True).strip()


def append_token_to_inputs(
    model_inputs: Dict[str, torch.Tensor],
    token_id: int,
) -> Dict[str, torch.Tensor]:
    token = torch.tensor(
        [[token_id]],
        dtype=model_inputs["input_ids"].dtype,
        device=model_inputs["input_ids"].device,
    )
    result = {"input_ids": torch.cat([model_inputs["input_ids"], token], dim=1)}
    if "attention_mask" in model_inputs:
        mask = torch.ones(
            (model_inputs["attention_mask"].shape[0], 1),
            dtype=model_inputs["attention_mask"].dtype,
            device=model_inputs["attention_mask"].device,
        )
        result["attention_mask"] = torch.cat([model_inputs["attention_mask"], mask], dim=1)
    return result


def score_variant_sequence_by_layer(
    model: Any,
    output_head: Any,
    final_norm_module: Any | None,
    base_inputs: Dict[str, torch.Tensor],
    base_hidden_states: Sequence[torch.Tensor],
    token_ids: Sequence[int],
) -> List[float]:
    scores = [0.0] * (len(base_hidden_states) - 1)
    current_inputs = base_inputs
    current_hidden_states = base_hidden_states
    for position, token_id in enumerate(token_ids):
        for layer_index in range(1, len(current_hidden_states)):
            hidden = current_hidden_states[layer_index][:, -1, :]
            hidden = apply_readout_transform(
                hidden,
                final_norm_module=final_norm_module,
                is_last_hidden_state=layer_index == len(current_hidden_states) - 1,
            )
            with torch.inference_mode():
                scores[layer_index - 1] += float(output_head(hidden).squeeze(0)[token_id])
        if position != len(token_ids) - 1:
            current_inputs = append_token_to_inputs(current_inputs, token_id)
            current_hidden_states = forward_hidden_states(model, current_inputs)
    return scores


def score_option_labels_by_layer(
    model: Any,
    output_head: Any,
    final_norm_module: Any | None,
    base_inputs: Dict[str, torch.Tensor],
    base_hidden_states: Sequence[torch.Tensor],
    option_variant_map: Dict[int, List[Dict[str, Any]]],
) -> List[Dict[int, float]]:
    per_layer = [
        {label: float("-inf") for label in VALID_LABELS}
        for _ in range(len(base_hidden_states) - 1)
    ]
    for label, variants in option_variant_map.items():
        best: Optional[List[float]] = None
        for variant in variants:
            scores = score_variant_sequence_by_layer(
                model,
                output_head,
                final_norm_module,
                base_inputs,
                base_hidden_states,
                variant["token_ids"],
            )
            best = scores if best is None else [max(a, b) for a, b in zip(best, scores)]
        if best is None:
            raise RuntimeError(f"No score produced for label {label}.")
        for layer_offset, score in enumerate(best):
            per_layer[layer_offset][label] = score
    return per_layer


def stable_option_softmax(option_logits: Dict[int, float]) -> Dict[int, float]:
    max_logit = max(option_logits.values())
    exponentials = {
        label: math.exp(option_logits[label] - max_logit) for label in VALID_LABELS
    }
    denominator = sum(exponentials.values())
    return {label: exponentials[label] / denominator for label in VALID_LABELS}


def compute_layer_metrics(
    option_logits: Dict[int, float],
    reference_label: Optional[int],
) -> Dict[str, Any]:
    probabilities = stable_option_softmax(option_logits)
    argmax_label = max(VALID_LABELS, key=lambda label: probabilities[label])
    return {
        **{f"z{label}": option_logits[label] for label in VALID_LABELS},
        **{f"p{label}": probabilities[label] for label in VALID_LABELS},
        "p_reference": (
            probabilities[reference_label] if reference_label in VALID_LABELS else None
        ),
        "label_space_concentration": max(probabilities.values()),
        "layer_argmax_label": argmax_label,
    }


def save_frame(frame: pd.DataFrame, path: Path, output_format: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if output_format == "parquet":
        frame.to_parquet(path, index=False)
    else:
        frame.to_csv(path, index=False)


def build_metadata_block(
    *,
    model_name: str,
    model_slug: str,
    task_group: str,
    stage: str,
    dataset_name: str,
    prompt_condition: str,
    prompt_system_file: Path,
    prompt_user_file: Path,
    input_file: Path,
) -> Dict[str, Any]:
    return {
        "model_name": model_name,
        "model_slug": model_slug,
        "task_group": task_group,
        "stage": stage,
        "dataset_name": dataset_name,
        "prompt_condition": prompt_condition,
        "prompt_system_file": prompt_system_file.name,
        "prompt_user_file": prompt_user_file.name,
        "input_file": input_file.name,
    }


def build_long_rows_for_item(
    *,
    model: Any,
    output_head: Any,
    final_norm_module: Any | None,
    option_variant_map: Dict[int, List[Dict[str, Any]]],
    prompt_inputs: Dict[str, torch.Tensor],
    prompt_hidden_states: Sequence[torch.Tensor],
    metadata_block: Dict[str, Any],
    item_id: Any,
    original_index: int,
    sentence: str,
    gold_fields: Dict[str, Any],
    generated_text: str,
    parsed_label_numeric: Optional[int],
    task_group: str,
) -> List[Dict[str, Any]]:
    del task_group
    reference_label = coerce_label_numeric(gold_fields.get("gold_label_numeric"))
    per_layer_logits = score_option_labels_by_layer(
        model,
        output_head,
        final_norm_module,
        prompt_inputs,
        prompt_hidden_states,
        option_variant_map,
    )
    n_layers = len(per_layer_logits)
    rows = []
    for layer, logits in enumerate(per_layer_logits, start=1):
        rows.append(
            {
                **metadata_block,
                "item_id": item_id,
                "original_index": original_index,
                "sentence": sentence,
                "gold_label_numeric": reference_label,
                "generated_text": generated_text,
                "parsed_label_numeric": parsed_label_numeric,
                "is_valid_generation": parsed_label_numeric in VALID_LABELS,
                "layer": layer,
                "relative_layer_depth": layer / n_layers,
                **compute_layer_metrics(logits, reference_label),
            }
        )
    return rows


def build_example_rows(long_frame: pd.DataFrame) -> pd.DataFrame:
    final_rows = (
        long_frame.sort_values(["original_index", "layer"])
        .groupby("original_index", as_index=False)
        .tail(1)
        .copy()
    )
    final_rows["base_reference_aligned"] = (
        final_rows["parsed_label_numeric"] == final_rows["gold_label_numeric"]
    ) & final_rows["is_valid_generation"]
    final_rows["final_layer"] = final_rows["layer"]
    for label in VALID_LABELS:
        final_rows[f"final_layer_p{label}"] = final_rows[f"p{label}"]
    final_rows["final_layer_p_reference"] = final_rows["p_reference"]
    final_rows["final_layer_label_space_concentration"] = final_rows[
        "label_space_concentration"
    ]
    final_rows["final_layer_argmax_label"] = final_rows["layer_argmax_label"]
    final_rows["final_layer_matches_generation"] = (
        final_rows["final_layer_argmax_label"] == final_rows["parsed_label_numeric"]
    ) & final_rows["is_valid_generation"]
    return final_rows.loc[:, EXAMPLE_OUTPUT_COLUMNS].reset_index(drop=True)


def build_layer_summary(long_frame: pd.DataFrame) -> pd.DataFrame:
    grouped = long_frame.groupby(
        [
            "model_name",
            "model_slug",
            "task_group",
            "stage",
            "dataset_name",
            "prompt_condition",
            "prompt_system_file",
            "prompt_user_file",
            "input_file",
            "layer",
        ],
        as_index=False,
    )
    summary = grouped.agg(
        n_items=("original_index", "nunique"),
        valid_generation_rate=("is_valid_generation", "mean"),
        reference_alignment=("p_reference", "mean"),
        label_space_concentration=("label_space_concentration", "mean"),
        mean_p1=("p1", "mean"),
        mean_p2=("p2", "mean"),
        mean_p3=("p3", "mean"),
        mean_p4=("p4", "mean"),
    )
    return summary.loc[:, LAYER_SUMMARY_COLUMNS].sort_values("layer").reset_index(drop=True)


def validate_long_output(long_frame: pd.DataFrame) -> None:
    missing = set(LONG_OUTPUT_COLUMNS) - set(long_frame.columns)
    if missing:
        raise ValueError(f"Long output is missing columns: {sorted(missing)}")
    probability_sum = long_frame[[f"p{label}" for label in VALID_LABELS]].sum(axis=1)
    if float((probability_sum - 1).abs().max()) > 1e-6:
        raise ValueError("Four-label probabilities do not sum to one.")
    if not long_frame["gold_label_numeric"].isin(VALID_LABELS).all():
        raise ValueError("Reference labels must be in {1,2,3,4}.")


def validate_example_output(example_frame: pd.DataFrame) -> None:
    missing = set(EXAMPLE_OUTPUT_COLUMNS) - set(example_frame.columns)
    if missing:
        raise ValueError(f"Example output is missing columns: {sorted(missing)}")
    if example_frame["original_index"].duplicated().any():
        raise ValueError("Example output contains duplicate original_index values.")


def build_output_paths(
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=sorted(DATASET_CONFIGS), default="")
    parser.add_argument("--datasets", nargs="+", choices=sorted(DATASET_CONFIGS), default=[])
    parser.add_argument("--output_dir", type=Path, default=ROOT_DIR / "outputs")
    parser.add_argument("--model_name", choices=SUPPORTED_MODELS, required=True)
    parser.add_argument("--prompt_condition", choices=ALL_PROMPT_CONDITIONS, required=True)
    parser.add_argument("--prompt_dir", type=Path, default=DEFAULT_PROMPT_DIR)
    parser.add_argument("--output_format", choices=("csv", "parquet"), default="parquet")
    parser.add_argument("--max_new_tokens", type=int, default=3)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--gpu_id", default="auto")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--save_every", type=int, default=0)
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--no_tqdm", action="store_true")
    parser.add_argument("--debug_logit_lens", action="store_true")
    return parser.parse_args()


def resolve_run_specs(args: argparse.Namespace) -> List[Dict[str, Any]]:
    if bool(args.dataset) == bool(args.datasets):
        raise ValueError("Provide exactly one of --dataset or --datasets.")
    names = args.datasets or [args.dataset]
    specs = []
    for name in dict.fromkeys(names):
        config = DATASET_CONFIGS[name]
        if args.prompt_condition not in DATASET_PROMPT_SPECS[name]:
            raise ValueError(
                f"{args.prompt_condition} is not available for {name}; "
                f"choose from {sorted(DATASET_PROMPT_SPECS[name])}."
            )
        specs.append({"dataset_name": name, **config})
    return specs


def prepare_dataset_frame(
    dataset: pd.DataFrame,
    *,
    dataset_name: str,
    config: Dict[str, Any],
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    required = set(config["required_prompt_columns"]) | {
        config["sentence_column"],
        config["id_column"],
        config["gold_label_column"],
    }
    missing = sorted(required - set(dataset.columns))
    if missing:
        raise KeyError(f"{dataset_name} is missing columns: {missing}")
    source_rows = len(dataset)
    dataset = dataset.copy()
    dataset["__original_index__"] = dataset.index
    if config.get("filter_option_count") is not None:
        dataset = dataset.loc[
            pd.to_numeric(dataset["option_count"], errors="coerce")
            == config["filter_option_count"]
        ].copy()
    if config.get("deduplicate_id_keep"):
        dataset = dataset.drop_duplicates(
            subset=[config["id_column"]],
            keep=config["deduplicate_id_keep"],
        ).copy()
    if dataset[list(required)].isna().any().any():
        raise ValueError(f"{dataset_name} contains missing required values.")
    references = dataset[config["gold_label_column"]].map(coerce_label_numeric)
    if references.isna().any():
        raise ValueError(f"{dataset_name} contains reference labels outside 1-4.")
    return dataset, {
        "source_rows": source_rows,
        "effective_items": len(dataset),
        "reference_label_distribution": {
            str(int(label)): int(count)
            for label, count in references.value_counts().sort_index().items()
        },
    }


def run_single_dataset(
    *,
    args: argparse.Namespace,
    prompt_spec: Dict[str, Any],
    output_dir: Path,
    tokenizer: Any,
    model: Any,
    output_head: Any,
    final_norm_path: Optional[str],
    final_norm_module: Any | None,
    option_variant_map: Dict[int, List[Dict[str, Any]]],
    dataset_name: str,
    config: Dict[str, Any],
) -> None:
    input_file = Path(config["input_file"]).resolve()
    dataset, dataset_summary = prepare_dataset_frame(
        load_table(input_file),
        dataset_name=dataset_name,
        config=config,
    )
    if args.limit:
        dataset = dataset.head(args.limit)
    metadata_block = build_metadata_block(
        model_name=args.model_name,
        model_slug=safe_filename(args.model_name),
        task_group=config["task_group"],
        stage="base",
        dataset_name=dataset_name,
        prompt_condition=args.prompt_condition,
        prompt_system_file=prompt_spec["system_path"],
        prompt_user_file=prompt_spec["user_path"],
        input_file=input_file,
    )
    paths = build_output_paths(
        output_dir,
        args.model_name,
        args.prompt_condition,
        dataset_name,
        args.output_format,
    )
    paths["run_dir"].mkdir(parents=True, exist_ok=True)
    if not args.overwrite:
        existing = [paths[key] for key in ("long", "examples", "layer_summary", "metadata") if paths[key].exists()]
        if existing:
            raise FileExistsError("Outputs already exist:\n" + "\n".join(map(str, existing)))

    iterator: Iterable[Tuple[Any, pd.Series]] = dataset.iterrows()
    if not args.no_tqdm:
        from tqdm import tqdm

        iterator = tqdm(iterator, total=len(dataset), desc=f"base:{dataset_name}")

    model_device = str(next(model.parameters()).device)
    long_rows: List[Dict[str, Any]] = []
    part_paths: List[Path] = []
    num_layers = 0
    debug_printed = False
    for _, row in iterator:
        row_values = {
            key: None if pd.isna(value) else value for key, value in row.to_dict().items()
        }
        sentence = str(row[config["sentence_column"]])
        row_values.setdefault("sentence", sentence)
        row_values.setdefault("text", sentence)
        user_prompt = render_user_prompt(prompt_spec["user_text"], row_values)
        messages = [
            {"role": "system", "content": prompt_spec["system_text"]},
            {"role": "user", "content": user_prompt},
        ]
        prompt_inputs = tokenize_prompt(
            tokenizer,
            build_prompt_from_messages(tokenizer, messages),
            model_device,
        )
        generated_text = generate_label_text(
            model,
            prompt_inputs,
            tokenizer,
            args.max_new_tokens,
            args.temperature,
            args.top_p,
        )
        hidden_states = forward_hidden_states(model, prompt_inputs)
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
        long_rows.extend(
            build_long_rows_for_item(
                model=model,
                output_head=output_head,
                final_norm_module=final_norm_module,
                option_variant_map=option_variant_map,
                prompt_inputs=prompt_inputs,
                prompt_hidden_states=hidden_states,
                metadata_block=metadata_block,
                item_id=row[config["id_column"]],
                original_index=int(row["__original_index__"]),
                sentence=sentence,
                gold_fields={
                    "gold_label_numeric": coerce_label_numeric(
                        row[config["gold_label_column"]]
                    )
                },
                generated_text=generated_text,
                parsed_label_numeric=parse_generated_label_numeric(generated_text),
                task_group=config["task_group"],
            )
        )
        if args.save_every and len(long_rows) >= args.save_every * num_layers:
            chunk = pd.DataFrame(long_rows, columns=LONG_OUTPUT_COLUMNS)
            part = paths["parts_dir"] / f"long_part_{len(part_paths):05d}.{args.output_format}"
            save_frame(chunk, part, args.output_format)
            part_paths.append(part)
            long_rows.clear()

    if part_paths:
        if long_rows:
            part = paths["parts_dir"] / f"long_part_{len(part_paths):05d}.{args.output_format}"
            save_frame(pd.DataFrame(long_rows, columns=LONG_OUTPUT_COLUMNS), part, args.output_format)
            part_paths.append(part)
        long_frame = pd.concat([load_table(path) for path in part_paths], ignore_index=True)
    else:
        long_frame = pd.DataFrame(long_rows, columns=LONG_OUTPUT_COLUMNS)
    if long_frame.empty:
        raise ValueError(f"No rows were produced for {dataset_name}.")

    examples = build_example_rows(long_frame)
    layer_summary = build_layer_summary(long_frame)
    validate_long_output(long_frame)
    validate_example_output(examples)
    save_frame(long_frame, paths["long"], args.output_format)
    save_frame(examples, paths["examples"], args.output_format)
    save_frame(layer_summary, paths["layer_summary"], args.output_format)
    metadata = {
        **metadata_block,
        "dataset_summary": dataset_summary,
        "n_items": len(examples),
        "n_layers": num_layers,
        "label_token_ids": summarize_option_variant_map(option_variant_map),
        "output_head_class": output_head.__class__.__name__,
        "final_norm_path": final_norm_path,
        "long_output_file": portable_metadata_path(paths["long"]),
        "example_output_file": portable_metadata_path(paths["examples"]),
        "layer_summary_output_file": portable_metadata_path(paths["layer_summary"]),
    }
    paths["metadata"].write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"[DONE] {dataset_name}: items={len(examples)} layers={num_layers}")

    for part in part_paths:
        part.unlink(missing_ok=True)
    if paths["parts_dir"].exists():
        paths["parts_dir"].rmdir()


def main() -> None:
    args = parse_args()
    if args.max_new_tokens <= 0:
        raise ValueError("--max_new_tokens must be positive.")
    if args.limit < 0 or args.save_every < 0:
        raise ValueError("--limit and --save_every must be non-negative.")
    run_specs = resolve_run_specs(args)
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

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

    for run_spec in run_specs:
        dataset_name = run_spec.pop("dataset_name")
        prompt_spec = load_prompt_spec(
            args.prompt_dir.resolve(),
            args.prompt_condition,
            dataset_name,
            run_spec["task_group"],
        )
        run_single_dataset(
            args=args,
            prompt_spec=prompt_spec,
            output_dir=output_dir,
            tokenizer=tokenizer,
            model=model,
            output_head=output_head,
            final_norm_path=final_norm_path,
            final_norm_module=final_norm_module,
            option_variant_map=option_variant_map,
            dataset_name=dataset_name,
            config=run_spec,
        )


if __name__ == "__main__":
    main()
