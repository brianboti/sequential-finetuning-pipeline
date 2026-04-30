from __future__ import annotations

import random
import re
from pathlib import Path
from typing import Any

from assignment3.utils.io import write_jsonl


CATEGORY_PATTERNS: list[tuple[str, tuple[str, ...]]] = [
    ("summarization", ("summarize", "summary", "tl;dr", "main points")),
    ("rewriting", ("rewrite", "rephrase", "edit", "improve", "polish")),
    ("brainstorming", ("brainstorm", "ideas", "creative", "story", "poem")),
    ("classification", ("classify", "label", "categorize", "sentiment")),
    ("extraction", ("extract", "list", "identify", "find all")),
    ("qa", ("what", "who", "when", "where", "why", "how", "question", "answer")),
]


def infer_instruction_category(record: dict[str, Any], instruction: str) -> str:
    explicit = record.get("category") or record.get("task_type")
    if explicit:
        return str(explicit).strip().lower().replace(" ", "_")

    normalized = re.sub(r"\s+", " ", instruction.strip().lower())
    for category, keywords in CATEGORY_PATTERNS:
        if any(keyword in normalized for keyword in keywords):
            return category
    return "general_generation"


def normalize_alpaca_record(record: dict[str, Any], record_id: int) -> dict[str, Any]:
    instruction = record.get("instruction") or record.get("prompt") or record.get("question") or ""
    user_input = record.get("input") or record.get("context") or ""
    output = record.get("output") or record.get("response") or record.get("answer") or ""
    category = infer_instruction_category(record, str(instruction))
    return {
        "prompt_id": record.get("id") or f"alpaca_{record_id:05d}",
        "instruction": str(instruction).strip(),
        "input": str(user_input).strip(),
        "output": str(output).strip(),
        "category": category,
        "metadata": {
            "source": record.get("source", "alpaca"),
            "category": category,
        },
    }


def is_valid_alpaca_record(record: dict[str, Any]) -> bool:
    instruction = record.get("instruction", "").strip()
    output = record.get("output", "").strip()
    if len(instruction.split()) < 2 or not output:
        return False
    if instruction == output:
        return False
    return True


def load_alpaca_source(source: str, split: str) -> list[dict[str, Any]]:
    from datasets import load_dataset

    if source.endswith(".json") or source.endswith(".jsonl"):
        dataset = load_dataset("json", data_files=source, split="train")
    else:
        dataset = load_dataset(source, split=split)
    return [normalize_alpaca_record(example, idx) for idx, example in enumerate(dataset)]


def split_examples(
    examples: list[dict[str, Any]],
    eval_size: int,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    shuffled = list(examples)
    random.Random(seed).shuffle(shuffled)
    eval_count = min(eval_size, max(1, len(shuffled) // 10))
    eval_examples = shuffled[:eval_count]
    train_examples = shuffled[eval_count:]
    return train_examples, eval_examples


def prepare_alpaca_dataset(
    source: str,
    split: str,
    train_path: str | Path,
    eval_path: str | Path,
    eval_size: int,
    seed: int,
    max_examples: int | None = None,
) -> dict[str, int]:
    loaded_examples = load_alpaca_source(source, split)
    if max_examples is not None:
        loaded_examples = loaded_examples[:max_examples]
    examples = [example for example in loaded_examples if is_valid_alpaca_record(example)]
    train_examples, eval_examples = split_examples(examples, eval_size=eval_size, seed=seed)
    write_jsonl(train_path, train_examples)
    write_jsonl(eval_path, eval_examples)
    return {
        "loaded_examples": len(loaded_examples),
        "removed_examples": len(loaded_examples) - len(examples),
        "train_examples": len(train_examples),
        "eval_examples": len(eval_examples),
    }


def format_sft_text(example: dict[str, Any]) -> str:
    chunks = [
        "### Instruction:",
        example["instruction"],
    ]
    if example.get("input"):
        chunks.extend(["", "### Input:", example["input"]])
    chunks.extend(["", "### Response:", example["output"]])
    return "\n".join(chunks).strip()
