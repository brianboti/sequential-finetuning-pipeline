from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from assignment3.config import load_config, resolve_path
from assignment3.utils.io import read_jsonl, write_json


GROUP_LABELS = {
    "A": "regressions_after_stage2",
    "B": "improvements_after_stage2",
    "tie": "stable_after_stage2",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Select qualitative Checkpoint 1 vs Checkpoint 2 examples for the report.",
    )
    parser.add_argument("--config", default="configs/experiment.yaml")
    parser.add_argument(
        "--stage1-predictions",
        default="artifacts/checkpoint_1_outputs/alpaca_predictions.jsonl",
    )
    parser.add_argument(
        "--stage2-predictions",
        default="artifacts/checkpoint_2_outputs/alpaca_predictions.jsonl",
    )
    parser.add_argument(
        "--judge-output",
        default="artifacts/judge_scores/checkpoint1_vs_checkpoint2.jsonl",
    )
    parser.add_argument("--examples-per-group", type=int, default=3)
    parser.add_argument(
        "--output-json",
        default="artifacts/summary/qualitative_examples.json",
    )
    parser.add_argument(
        "--output-md",
        default="artifacts/summary/qualitative_examples.md",
    )
    return parser.parse_args()


def markdown_escape(text: Any) -> str:
    return str(text).replace("\n", " ").strip()


def build_examples(
    stage1_rows: dict[str, dict[str, Any]],
    stage2_rows: dict[str, dict[str, Any]],
    judge_rows: list[dict[str, Any]],
    examples_per_group: int,
) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = {label: [] for label in GROUP_LABELS.values()}
    for judge_row in judge_rows:
        winner = str(judge_row.get("winner", "tie"))
        group = GROUP_LABELS.get(winner, GROUP_LABELS["tie"])
        if len(grouped[group]) >= examples_per_group:
            continue
        prompt_id = judge_row["prompt_id"]
        stage1 = stage1_rows.get(prompt_id)
        stage2 = stage2_rows.get(prompt_id)
        if not stage1 or not stage2:
            continue
        grouped[group].append(
            {
                "prompt_id": prompt_id,
                "category": stage1.get("category", ""),
                "instruction": stage1["instruction"],
                "input": stage1.get("input", ""),
                "checkpoint_1_response": stage1["prediction"],
                "checkpoint_2_response": stage2["prediction"],
                "judge_winner": winner,
                "judge_justification": judge_row.get("justification", ""),
                "checkpoint_1_scores": judge_row.get("response_a_scores", {}),
                "checkpoint_2_scores": judge_row.get("response_b_scores", {}),
            }
        )
    return grouped


def render_markdown(grouped: dict[str, list[dict[str, Any]]]) -> str:
    lines = ["# Qualitative Stage 1 vs Stage 2 Examples", ""]
    titles = {
        "regressions_after_stage2": "Regressions After Stage 2",
        "improvements_after_stage2": "Improvements After Stage 2",
        "stable_after_stage2": "Stable Or Tied Examples",
    }
    for group, title in titles.items():
        lines.extend([f"## {title}", ""])
        examples = grouped.get(group, [])
        if not examples:
            lines.extend(["No examples selected for this group.", ""])
            continue
        for example in examples:
            lines.extend(
                [
                    f"### {example['prompt_id']}",
                    "",
                    f"Category: `{example.get('category') or 'unknown'}`",
                    "",
                    "Prompt:",
                    "",
                    f"> {markdown_escape(example['instruction'])}",
                    "",
                ]
            )
            if example.get("input"):
                lines.extend(["Input:", "", f"> {markdown_escape(example['input'])}", ""])
            lines.extend(
                [
                    "Checkpoint 1:",
                    "",
                    f"> {markdown_escape(example['checkpoint_1_response'])}",
                    "",
                    "Checkpoint 2:",
                    "",
                    f"> {markdown_escape(example['checkpoint_2_response'])}",
                    "",
                    "Judge note:",
                    "",
                    f"> {markdown_escape(example['judge_justification'])}",
                    "",
                ]
            )
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    stage1_rows = {
        row["prompt_id"]: row
        for row in read_jsonl(resolve_path(config, args.stage1_predictions))
    }
    stage2_rows = {
        row["prompt_id"]: row
        for row in read_jsonl(resolve_path(config, args.stage2_predictions))
    }
    judge_rows = read_jsonl(resolve_path(config, args.judge_output))
    grouped = build_examples(stage1_rows, stage2_rows, judge_rows, args.examples_per_group)

    output_json = resolve_path(config, args.output_json)
    output_md = resolve_path(config, args.output_md)
    write_json(output_json, grouped)
    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_md.write_text(render_markdown(grouped), encoding="utf-8")
    print({"output_json": str(output_json), "output_md": str(output_md)})


if __name__ == "__main__":
    main()
