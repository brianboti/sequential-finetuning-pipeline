from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any

from assignment3.utils.io import read_jsonl, write_jsonl
from assignment3.utils.json_utils import parse_json
from assignment3.utils.prompting import render_template


JUDGE_DIMENSIONS = (
    "instruction_following",
    "correctness",
    "clarity",
    "completeness",
    "structured_output_validity",
    "hallucination_risk",
)


class JudgeClient:
    def __init__(
        self,
        model_name: str,
        temperature: float = 0.0,
        max_tokens: int = 900,
        max_retries: int = 3,
    ) -> None:
        from openai import OpenAI

        self.client = OpenAI(
            api_key=os.getenv("OPENAI_API_KEY"),
            base_url=os.getenv("OPENAI_BASE_URL") or os.getenv("UTSA_BASE_URL") or None,
        )
        self.model_name = model_name
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.max_retries = max_retries

    def compare(self, prompt: str) -> dict[str, Any]:
        last_error: Exception | None = None
        for _ in range(self.max_retries):
            try:
                response = self.client.chat.completions.create(
                    model=self.model_name,
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                    messages=[
                        {"role": "system", "content": "Return only valid JSON."},
                        {"role": "user", "content": prompt},
                    ],
                )
                content = response.choices[0].message.content
                if not content:
                    raise ValueError("Judge model returned an empty response.")
                parsed = parse_json(content)
                if not isinstance(parsed, dict):
                    raise ValueError("Judge response was not a JSON object.")
                return parsed
            except Exception as exc:  # noqa: BLE001
                last_error = exc
        raise ValueError(f"Judge model failed after retries: {last_error}") from last_error


def normalize_winner(raw_winner: str | None) -> str:
    normalized = str(raw_winner or "tie").strip().lower()
    if normalized == "a":
        return "A"
    if normalized == "b":
        return "B"
    return "tie"


def remap_judge_output(judged: dict[str, Any], swapped: bool) -> dict[str, Any]:
    normalized = dict(judged)
    normalized["winner"] = normalize_winner(judged.get("winner"))
    if not swapped:
        return normalized

    remapped = dict(normalized)
    if normalized["winner"] == "A":
        remapped["winner"] = "B"
    elif normalized["winner"] == "B":
        remapped["winner"] = "A"
    remapped["response_a_scores"] = normalized.get("response_b_scores", {})
    remapped["response_b_scores"] = normalized.get("response_a_scores", {})
    return remapped


def average_score(outputs: list[dict[str, Any]], response_key: str, dimension: str) -> float:
    values = [
        float(row.get(response_key, {}).get(dimension))
        for row in outputs
        if row.get(response_key, {}).get(dimension) is not None
    ]
    return sum(values) / len(values) if values else 0.0


def run_pairwise_judge(
    template_path: str | Path,
    model_name: str,
    responses_a_path: str | Path,
    responses_b_path: str | Path,
    checkpoint_a: str,
    checkpoint_b: str,
    output_path: str | Path,
    seed: int = 42,
) -> dict[str, Any]:
    rows_a = {row["prompt_id"]: row for row in read_jsonl(responses_a_path)}
    rows_b = {row["prompt_id"]: row for row in read_jsonl(responses_b_path)}
    prompt_ids = sorted(set(rows_a) & set(rows_b))
    client = JudgeClient(model_name=model_name)

    outputs: list[dict[str, Any]] = []
    rng = random.Random(seed)
    for prompt_id in prompt_ids:
        swapped = rng.random() < 0.5
        displayed_a = rows_b[prompt_id] if swapped else rows_a[prompt_id]
        displayed_b = rows_a[prompt_id] if swapped else rows_b[prompt_id]
        displayed_checkpoint_a = checkpoint_b if swapped else checkpoint_a
        displayed_checkpoint_b = checkpoint_a if swapped else checkpoint_b
        rendered_prompt = render_template(
            template_path,
            {
                "prompt_id": prompt_id,
                "checkpoint_a": displayed_checkpoint_a,
                "checkpoint_b": displayed_checkpoint_b,
                "instruction": rows_a[prompt_id]["instruction"],
                "input_text": rows_a[prompt_id].get("input", ""),
                "response_a": displayed_a["prediction"],
                "response_b": displayed_b["prediction"],
                "reference_output": rows_a[prompt_id].get("reference_output", ""),
            },
        )
        judged = remap_judge_output(client.compare(rendered_prompt), swapped=swapped)
        judged["prompt_id"] = prompt_id
        judged["checkpoint_a"] = checkpoint_a
        judged["checkpoint_b"] = checkpoint_b
        judged["response_order_swapped"] = swapped
        outputs.append(judged)

    write_jsonl(output_path, outputs)
    wins_a = sum(1 for row in outputs if row.get("winner") == "A")
    wins_b = sum(1 for row in outputs if row.get("winner") == "B")
    ties = sum(1 for row in outputs if row.get("winner") == "tie")
    total = len(outputs)
    return {
        "num_examples": total,
        "checkpoint_a_win_rate": wins_a / total if total else 0.0,
        "checkpoint_b_win_rate": wins_b / total if total else 0.0,
        "tie_rate": ties / total if total else 0.0,
        "avg_response_a_scores": {
            dimension: average_score(outputs, "response_a_scores", dimension)
            for dimension in JUDGE_DIMENSIONS
        },
        "avg_response_b_scores": {
            dimension: average_score(outputs, "response_b_scores", dimension)
            for dimension in JUDGE_DIMENSIONS
        },
    }
