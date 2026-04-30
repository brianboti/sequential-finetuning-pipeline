from __future__ import annotations

import json
from typing import Any


def parse_json_strict(text: str) -> Any:
    return json.loads(text)


def parse_json(text: str) -> Any:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        extracted = extract_json_block(text)
        if extracted is None:
            raise
        return json.loads(extracted)


def is_valid_json(text: str) -> bool:
    try:
        parse_json(text)
        return True
    except json.JSONDecodeError:
        return False


def is_strict_valid_json(text: str) -> bool:
    try:
        parse_json_strict(text)
        return True
    except json.JSONDecodeError:
        return False


def extract_json_block(text: str) -> str | None:
    start_candidates = [idx for idx in (text.find("{"), text.find("[")) if idx != -1]
    if not start_candidates:
        return None
    start = min(start_candidates)

    for end in range(len(text), start, -1):
        candidate = text[start:end].strip()
        if not candidate:
            continue
        try:
            json.loads(candidate)
            return candidate
        except json.JSONDecodeError:
            continue
    return None


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(",", ":"))
