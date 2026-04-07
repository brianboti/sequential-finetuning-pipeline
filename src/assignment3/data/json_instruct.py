from __future__ import annotations

import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from assignment3.utils.io import read_jsonl, write_jsonl
from assignment3.utils.json_utils import is_valid_json
from assignment3.utils.prompting import render_template


@dataclass
class TeacherClient:
    model_name: str
    temperature: float = 0.2
    max_tokens: int = 900

    def __post_init__(self) -> None:
        from openai import OpenAI

        self.client = OpenAI(
            api_key=os.getenv("OPENAI_API_KEY"),
            base_url=os.getenv("OPENAI_BASE_URL") or None,
        )

    def generate_json(self, system_prompt: str, user_prompt: str) -> str:
        response = self.client.chat.completions.create(
            model=self.model_name,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        content = response.choices[0].message.content
        if not content:
            raise ValueError("Teacher model returned an empty response.")
        return content.strip()


def split_seed_prompts(
    rows: list[dict[str, Any]],
    eval_size: int,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    train_rows = [row for row in rows if row.get("split") == "train"]
    eval_rows = [row for row in rows if row.get("split") == "eval"]
    if train_rows or eval_rows:
        return train_rows, eval_rows

    shuffled = list(rows)
    random.Random(seed).shuffle(shuffled)
    eval_count = min(eval_size, max(1, len(shuffled) // 5))
    return shuffled[eval_count:], shuffled[:eval_count]


def normalize_json_example(seed_row: dict[str, Any], output_text: str) -> dict[str, Any]:
    return {
        "prompt_id": seed_row["prompt_id"],
        "task_type": seed_row["task_type"],
        "instruction": seed_row["instruction"].strip(),
        "input": str(seed_row.get("input", "")).strip(),
        "schema": seed_row.get("schema"),
        "output": output_text.strip(),
        "metadata": seed_row.get("metadata", {}),
    }


def build_json_instruct_dataset(
    seed_prompts_path: str | Path,
    template_path: str | Path,
    train_path: str | Path,
    eval_path: str | Path,
    teacher_model: str,
    eval_size: int,
    seed: int,
    max_examples: int | None = None,
    use_reference_output: bool = False,
    max_regenerations: int = 3,
) -> dict[str, int]:
    rows = read_jsonl(seed_prompts_path)
    if max_examples is not None:
        rows = rows[:max_examples]
    train_rows, eval_rows = split_seed_prompts(rows, eval_size=eval_size, seed=seed)

    client = None if use_reference_output else TeacherClient(model_name=teacher_model)
    system_prompt = (
        "You are a careful data generation assistant. "
        "Return only valid JSON with no surrounding commentary."
    )

    def materialize(dataset_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        materialized: list[dict[str, Any]] = []
        for row in dataset_rows:
            if use_reference_output:
                teacher_output = row["reference_output"]
            else:
                prompt = render_template(template_path, {"example": row})
                teacher_output = ""
                for _ in range(max_regenerations):
                    candidate = client.generate_json(system_prompt, prompt)
                    if is_valid_json(candidate):
                        teacher_output = candidate
                        break
                if not teacher_output:
                    raise ValueError(f"Failed to generate valid JSON for {row['prompt_id']}.")
            materialized.append(normalize_json_example(row, teacher_output))
        return materialized

    train_examples = materialize(train_rows)
    eval_examples = [
        normalize_json_example(row, row["reference_output"])
        for row in eval_rows
    ]
    write_jsonl(train_path, train_examples)
    write_jsonl(eval_path, eval_examples)
    return {
        "train_examples": len(train_examples),
        "eval_examples": len(eval_examples),
    }
