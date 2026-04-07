from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from assignment3.utils.io import read_jsonl, write_json
from assignment3.utils.json_utils import canonical_json, parse_json


TYPE_ALIASES = {
    "str": str,
    "string": str,
    "int": int,
    "integer": int,
    "float": float,
    "number": (int, float),
    "bool": bool,
    "boolean": bool,
    "object": dict,
    "array": list,
}


def load_predictions_and_refs(predictions_path: str | Path, references_path: str | Path) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    predictions = read_jsonl(predictions_path)
    references = {row["prompt_id"]: row for row in read_jsonl(references_path)}
    return predictions, references


def flatten_json(value: Any, prefix: str = "") -> dict[str, str]:
    flattened: dict[str, str] = {}
    if isinstance(value, dict):
        for key, nested in value.items():
            joined = f"{prefix}.{key}" if prefix else key
            flattened.update(flatten_json(nested, joined))
    elif isinstance(value, list):
        for idx, nested in enumerate(value):
            joined = f"{prefix}[{idx}]"
            flattened.update(flatten_json(nested, joined))
    else:
        flattened[prefix] = json.dumps(value, sort_keys=True, ensure_ascii=True)
    return flattened


def matches_schema(candidate: Any, schema: Any) -> bool:
    if schema is None:
        return True
    if isinstance(schema, str):
        expected = TYPE_ALIASES.get(schema.lower())
        if expected is None:
            return True
        return isinstance(candidate, expected)
    if isinstance(schema, list):
        if not isinstance(candidate, list):
            return False
        if not schema:
            return True
        return all(matches_schema(item, schema[0]) for item in candidate)
    if isinstance(schema, dict):
        if not isinstance(candidate, dict):
            return False
        if set(candidate.keys()) != set(schema.keys()):
            return False
        return all(matches_schema(candidate[key], schema[key]) for key in schema)
    return True


def classify_invalid_json(raw_text: str) -> str:
    stripped = raw_text.strip()
    if not stripped:
        return "empty_output"
    if stripped.count("{") != stripped.count("}") or stripped.count("[") != stripped.count("]"):
        return "missing_brackets"
    if stripped.endswith(",") or stripped.endswith(":"):
        return "truncated_output"
    return "other_invalid_json"


def evaluate_json_predictions(
    predictions_path: str | Path,
    references_path: str | Path,
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    predictions, references = load_predictions_and_refs(predictions_path, references_path)

    total = len(predictions)
    valid_count = 0
    schema_match_count = 0
    exact_match_count = 0
    true_positive = 0
    predicted_total = 0
    reference_total = 0
    error_taxonomy: Counter[str] = Counter()

    for row in predictions:
        reference = references[row["prompt_id"]]
        reference_json = parse_json(reference["output"])

        try:
            predicted_json = parse_json(row["prediction"])
            valid_count += 1
        except json.JSONDecodeError:
            error_taxonomy[classify_invalid_json(row["prediction"])] += 1
            continue

        if matches_schema(predicted_json, reference.get("schema")):
            schema_match_count += 1
        else:
            error_taxonomy["wrong_type_or_keys"] += 1

        if canonical_json(predicted_json) == canonical_json(reference_json):
            exact_match_count += 1

        predicted_fields = flatten_json(predicted_json)
        reference_fields = flatten_json(reference_json)
        predicted_total += len(predicted_fields)
        reference_total += len(reference_fields)
        true_positive += sum(
            1 for key, value in predicted_fields.items() if reference_fields.get(key) == value
        )

    precision = true_positive / predicted_total if predicted_total else 0.0
    recall = true_positive / reference_total if reference_total else 0.0
    field_f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

    metrics = {
        "num_examples": total,
        "json_validity_rate": valid_count / total if total else 0.0,
        "schema_compliance_rate_total": schema_match_count / total if total else 0.0,
        "schema_compliance_rate_valid_only": schema_match_count / valid_count if valid_count else 0.0,
        "exact_match_accuracy": exact_match_count / total if total else 0.0,
        "field_level_precision": precision,
        "field_level_recall": recall,
        "field_level_f1": field_f1,
        "error_taxonomy": dict(error_taxonomy),
    }
    if output_path is not None:
        write_json(output_path, metrics)
    return metrics
