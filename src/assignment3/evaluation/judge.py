from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from assignment3.utils.io import read_jsonl, write_jsonl
from assignment3.utils.json_utils import parse_json
from assignment3.utils.prompting import render_template


class JudgeClient:
    def __init__(self, model_name: str, temperature: float = 0.0, max_tokens: int = 900) -> None:
        from openai import OpenAI

        self.client = OpenAI(
            api_key=os.getenv("OPENAI_API_KEY"),
            base_url=os.getenv("OPENAI_BASE_URL") or None,
        )
        self.model_name = model_name
        self.temperature = temperature
        self.max_tokens = max_tokens

    def compare(self, prompt: str) -> dict[str, Any]:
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


def run_pairwise_judge(
    template_path: str | Path,
    model_name: str,
    responses_a_path: str | Path,
    responses_b_path: str | Path,
    checkpoint_a: str,
    checkpoint_b: str,
    output_path: str | Path,
) -> dict[str, Any]:
    rows_a = {row["prompt_id"]: row for row in read_jsonl(responses_a_path)}
    rows_b = {row["prompt_id"]: row for row in read_jsonl(responses_b_path)}
    prompt_ids = sorted(set(rows_a) & set(rows_b))
    client = JudgeClient(model_name=model_name)

    outputs: list[dict[str, Any]] = []
    for prompt_id in prompt_ids:
        rendered_prompt = render_template(
            template_path,
            {
                "prompt_id": prompt_id,
                "checkpoint_a": checkpoint_a,
                "checkpoint_b": checkpoint_b,
                "instruction": rows_a[prompt_id]["instruction"],
                "input_text": rows_a[prompt_id].get("input", ""),
                "response_a": rows_a[prompt_id]["prediction"],
                "response_b": rows_b[prompt_id]["prediction"],
                "reference_output": rows_a[prompt_id].get("reference_output", ""),
            },
        )
        judged = client.compare(rendered_prompt)
        judged["prompt_id"] = prompt_id
        judged["checkpoint_a"] = checkpoint_a
        judged["checkpoint_b"] = checkpoint_b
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
    }
