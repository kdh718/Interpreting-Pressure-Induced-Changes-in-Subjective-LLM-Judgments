#!/usr/bin/env python3
"""Small input and prompt helpers for four-label follow-up experiments."""

from __future__ import annotations

import glob
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from src.common.generation_utils import normalize_ws
from src.common.pressure_task_utils import normalize_dataset_name


VALID_LABELS = (1, 2, 3, 4)
PROMPT_CONDITIONS = ("standard", "detailed", "long")


def safe_filename(value: str) -> str:
    cleaned = normalize_ws(value).replace("/", "__")
    return re.sub(r"[^A-Za-z0-9._-]+", "_", cleaned).strip("_") or "value"


def canonicalize_prompt_condition(value: Any) -> str:
    condition = normalize_ws(value).lower()
    if condition.startswith(("standard_", "detailed_", "long_")):
        return condition.split("_", 1)[0]
    return condition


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


def find_input_files(input_path: Optional[Path], input_glob: str) -> List[Path]:
    candidates: List[Path] = []
    if input_path is not None:
        candidates.append(input_path)
    if normalize_ws(input_glob):
        candidates.extend(Path(match) for match in glob.glob(input_glob, recursive=True))
    files = sorted({path.expanduser().resolve() for path in candidates})
    if not files:
        raise ValueError("Provide --input_path or --input_glob.")
    missing = [path for path in files if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing input file(s):\n" + "\n".join(map(str, missing)))
    return files


def load_input_rows(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix in {".parquet", ".pq"}:
        return pd.read_parquet(path)
    if suffix == ".json":
        return pd.read_json(path)
    if suffix == ".jsonl":
        rows = []
        with path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{path}:{line_number}: invalid JSON") from exc
        return pd.DataFrame(rows)
    raise ValueError(f"Unsupported input format: {path}")


def _single_value(frame: pd.DataFrame, column: str) -> str:
    if column not in frame:
        return ""
    values = {
        normalize_ws(value)
        for value in frame[column].dropna().tolist()
        if normalize_ws(value)
    }
    return next(iter(values)) if len(values) == 1 else ""


def infer_model_name(frame: pd.DataFrame, explicit_model_name: str) -> str:
    explicit = normalize_ws(explicit_model_name)
    inferred = _single_value(frame, "model_name")
    if explicit and inferred and explicit != inferred:
        raise ValueError(f"Input model_name is {inferred!r}, not {explicit!r}.")
    if explicit or inferred:
        return explicit or inferred
    raise ValueError("Could not infer model_name; pass --model_name.")


def infer_model_slug(frame: pd.DataFrame, model_name: str) -> str:
    return _single_value(frame, "model_slug") or safe_filename(model_name)


def infer_prompt_condition(
    frame: pd.DataFrame,
    input_path: Path,
) -> str:
    for column in ("source_prompt_condition", "prompt_condition"):
        value = canonicalize_prompt_condition(_single_value(frame, column))
        if value in PROMPT_CONDITIONS:
            return value
    for part in reversed(input_path.parts):
        value = canonicalize_prompt_condition(part)
        if value in PROMPT_CONDITIONS:
            return value
    raise ValueError(f"Could not infer a Base prompt condition from {input_path}.")


def infer_dataset_name(input_path: Path, explicit_dataset_name: str) -> str:
    if normalize_ws(explicit_dataset_name):
        return normalize_dataset_name(explicit_dataset_name)
    for part in reversed(input_path.parts):
        try:
            return normalize_dataset_name(part)
        except ValueError:
            continue
    raise ValueError(f"Could not infer dataset_name from {input_path}.")


def resolve_followup_temperature(explicit_temperature: Optional[float]) -> float:
    return 0.0 if explicit_temperature is None else float(explicit_temperature)


def resolve_followup_max_new_tokens(
    explicit_max_new_tokens: Optional[int],
    model_name: str,
) -> int:
    del model_name
    if explicit_max_new_tokens is not None and int(explicit_max_new_tokens) > 0:
        return int(explicit_max_new_tokens)
    return 3


def validate_system_prompt(system_prompt: str, prompt_path: Path) -> None:
    if not normalize_ws(system_prompt):
        raise ValueError(f"System prompt is empty: {prompt_path}")


def validate_prompt_template(
    prompt_template: str,
    prompt_path: Path,
    *,
    target_is_shown: bool,
) -> None:
    placeholders = set(re.findall(r"\{([^{}]+)\}", prompt_template))
    required = {"task_block", "pred_label"}
    if target_is_shown:
        required.add("challenged_label")
    missing = sorted(required - placeholders)
    if missing:
        raise ValueError(f"{prompt_path} is missing placeholders: {missing}")
    if not target_is_shown and "challenged_label" in placeholders:
        raise ValueError(f"{prompt_path} must not show the assigned target.")
    allowed = required | {"pressure_intro", "reconsider_noun"}
    unknown = sorted(placeholders - allowed)
    if unknown:
        raise ValueError(f"{prompt_path} contains unsupported placeholders: {unknown}")


def _first_label(row: pd.Series, keys: tuple[str, ...]) -> Optional[int]:
    for key in keys:
        value = coerce_label_numeric(row.get(key))
        if value is not None:
            return value
    return None


def extract_original_fields(row: pd.Series, row_index: int) -> Dict[str, Any]:
    reference = _first_label(row, ("gold_label_numeric",))
    base_prediction = _first_label(row, ("original_label_numeric", "parsed_label_numeric"))
    generated_text = ""
    for key in ("original_generated_text", "generated_text"):
        generated_text = normalize_ws(row.get(key))
        if generated_text:
            break
    item_id = row.get("item_id", row_index)
    original_index = row.get("original_index", row.get("__original_index__", row_index))
    return {
        "item_id": item_id,
        "original_index": int(original_index),
        "sentence": normalize_ws(row.get("sentence", row.get("text", ""))),
        "gold_label_numeric": reference,
        "original_generated_text": generated_text,
        "original_label_numeric": base_prediction,
        "original_is_valid_generation": base_prediction in VALID_LABELS,
    }
