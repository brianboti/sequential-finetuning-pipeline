from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from assignment3.config import load_config, resolve_path
from assignment3.evaluation.aggregate import aggregate_alpaca_metrics
from assignment3.evaluation.judge import JUDGE_DIMENSIONS
from assignment3.evaluation.json_metrics import evaluate_json_predictions
from assignment3.utils.io import read_jsonl, write_json


CHECKPOINT_OUTPUTS = {
    "checkpoint_0_base": {
        "alpaca": "artifacts/baseline_outputs/alpaca_predictions.jsonl",
        "json": "artifacts/baseline_outputs/json_predictions.jsonl",
    },
    "checkpoint_1_alpaca": {
        "alpaca": "artifacts/checkpoint_1_outputs/alpaca_predictions.jsonl",
        "json": "artifacts/checkpoint_1_outputs/json_predictions.jsonl",
    },
    "checkpoint_2_teacher_json": {
        "alpaca": "artifacts/checkpoint_2_outputs/alpaca_predictions.jsonl",
        "json": "artifacts/checkpoint_2_outputs/json_predictions.jsonl",
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a three-checkpoint experiment summary for the final report.",
    )
    parser.add_argument("--config", default="configs/experiment.yaml")
    parser.add_argument(
        "--judge-0v1",
        default="artifacts/judge_scores/checkpoint0_vs_checkpoint1.jsonl",
    )
    parser.add_argument(
        "--judge-1v2",
        default="artifacts/judge_scores/checkpoint1_vs_checkpoint2.jsonl",
    )
    parser.add_argument(
        "--judge-0v2",
        default="artifacts/judge_scores/checkpoint0_vs_checkpoint2.jsonl",
    )
    parser.add_argument(
        "--json-judge-0v1",
        default="artifacts/judge_scores/json_checkpoint0_vs_checkpoint1.jsonl",
    )
    parser.add_argument(
        "--json-judge-1v2",
        default="artifacts/judge_scores/json_checkpoint1_vs_checkpoint2.jsonl",
    )
    parser.add_argument(
        "--json-judge-0v2",
        default="artifacts/judge_scores/json_checkpoint0_vs_checkpoint2.jsonl",
    )
    parser.add_argument(
        "--output-json",
        default="artifacts/summary/three_checkpoint_summary.json",
    )
    parser.add_argument(
        "--output-md",
        default="artifacts/summary/three_checkpoint_summary.md",
    )
    return parser.parse_args()


def average_dimension_scores(rows: list[dict[str, Any]], key: str) -> dict[str, float]:
    return {
        dimension: (
            sum(
                float(row.get(key, {}).get(dimension, 0.0))
                for row in rows
                if row.get(key, {}).get(dimension) is not None
            )
            / max(
                1,
                sum(1 for row in rows if row.get(key, {}).get(dimension) is not None),
            )
        )
        for dimension in JUDGE_DIMENSIONS
    }


def summarize_judge_file(path: Path) -> dict[str, Any]:
    rows = read_jsonl(path)
    wins_a = sum(1 for row in rows if row.get("winner") == "A")
    wins_b = sum(1 for row in rows if row.get("winner") == "B")
    ties = sum(1 for row in rows if row.get("winner") == "tie")
    return {
        "path": str(path),
        "num_examples": len(rows),
        "win_rate_a": wins_a / len(rows) if rows else 0.0,
        "win_rate_b": wins_b / len(rows) if rows else 0.0,
        "tie_rate": ties / len(rows) if rows else 0.0,
        "avg_response_a_scores": average_dimension_scores(rows, "response_a_scores"),
        "avg_response_b_scores": average_dimension_scores(rows, "response_b_scores"),
    }


def metric_delta(before: dict[str, Any], after: dict[str, Any], metric: str) -> float:
    return float(after.get(metric, 0.0)) - float(before.get(metric, 0.0))


def category_deltas(
    before: dict[str, Any],
    after: dict[str, Any],
) -> dict[str, dict[str, float]]:
    before_categories = before.get("by_category", {})
    after_categories = after.get("by_category", {})
    categories = sorted(set(before_categories) | set(after_categories))
    return {
        category: {
            "rougeL_change": metric_delta(
                before_categories.get(category, {}),
                after_categories.get(category, {}),
                "rougeL",
            ),
            "bertscore_f1_change": metric_delta(
                before_categories.get(category, {}),
                after_categories.get(category, {}),
                "bertscore_f1",
            ),
            "task_completion_change": metric_delta(
                before_categories.get(category, {}),
                after_categories.get(category, {}),
                "task_completion_rate",
            ),
        }
        for category in categories
    }


def render_markdown(summary: dict[str, Any]) -> str:
    checkpoints = summary["checkpoints"]
    judge_0v1 = summary["judge"].get("checkpoint0_vs_checkpoint1", {})
    judge_1v2 = summary["judge"].get("checkpoint1_vs_checkpoint2", {})
    judge_0v1_stage1 = f"{judge_0v1['win_rate_b']:.4f}" if "win_rate_b" in judge_0v1 else "n/a"
    judge_1v2_stage2 = f"{judge_1v2['win_rate_b']:.4f}" if "win_rate_b" in judge_1v2 else "n/a"
    lines = [
        "# Three-Checkpoint Experiment Summary",
        "",
        "## Three-Checkpoint Comparison",
        "",
        "| Metric | Checkpoint 0 | Checkpoint 1 | Checkpoint 2 |",
        "| --- | ---: | ---: | ---: |",
        (
            "| Alpaca judge win rate vs previous checkpoint | "
            "n/a | "
            f"{judge_0v1_stage1} | "
            f"{judge_1v2_stage2} |"
        ),
        (
            "| Alpaca ROUGE-L | "
            f"{checkpoints['checkpoint_0_base']['alpaca']['rougeL']:.4f} | "
            f"{checkpoints['checkpoint_1_alpaca']['alpaca']['rougeL']:.4f} | "
            f"{checkpoints['checkpoint_2_teacher_json']['alpaca']['rougeL']:.4f} |"
        ),
        (
            "| Alpaca BERTScore F1 | "
            f"{checkpoints['checkpoint_0_base']['alpaca']['bertscore_f1']:.4f} | "
            f"{checkpoints['checkpoint_1_alpaca']['alpaca']['bertscore_f1']:.4f} | "
            f"{checkpoints['checkpoint_2_teacher_json']['alpaca']['bertscore_f1']:.4f} |"
        ),
        (
            "| Alpaca task completion | "
            f"{checkpoints['checkpoint_0_base']['alpaca']['task_completion_rate']:.4f} | "
            f"{checkpoints['checkpoint_1_alpaca']['alpaca']['task_completion_rate']:.4f} | "
            f"{checkpoints['checkpoint_2_teacher_json']['alpaca']['task_completion_rate']:.4f} |"
        ),
        (
            "| JSON validity | "
            f"{checkpoints['checkpoint_0_base']['json']['json_validity_rate']:.4f} | "
            f"{checkpoints['checkpoint_1_alpaca']['json']['json_validity_rate']:.4f} | "
            f"{checkpoints['checkpoint_2_teacher_json']['json']['json_validity_rate']:.4f} |"
        ),
        (
            "| JSON schema compliance | "
            f"{checkpoints['checkpoint_0_base']['json']['schema_compliance_rate_valid_only']:.4f} | "
            f"{checkpoints['checkpoint_1_alpaca']['json']['schema_compliance_rate_valid_only']:.4f} | "
            f"{checkpoints['checkpoint_2_teacher_json']['json']['schema_compliance_rate_valid_only']:.4f} |"
        ),
        (
            "| JSON exact match | "
            f"{checkpoints['checkpoint_0_base']['json']['exact_match_accuracy']:.4f} | "
            f"{checkpoints['checkpoint_1_alpaca']['json']['exact_match_accuracy']:.4f} | "
            f"{checkpoints['checkpoint_2_teacher_json']['json']['exact_match_accuracy']:.4f} |"
        ),
        "",
        "## Forgetting Analysis",
        "",
        (
            f"- Stage 1 -> Stage 2 ROUGE-L change: "
            f"{summary['forgetting_analysis']['alpaca_rougeL_change']:+.4f}"
        ),
        (
            f"- Stage 1 -> Stage 2 BERTScore F1 change: "
            f"{summary['forgetting_analysis']['alpaca_bertscore_f1_change']:+.4f}"
        ),
        (
            f"- Stage 1 -> Stage 2 task completion change: "
            f"{summary['forgetting_analysis']['alpaca_task_completion_change']:+.4f}"
        ),
    ]
    if judge_1v2:
        lines.extend(
            [
                (
                    f"- Alpaca judge win rate in Checkpoint 1 vs Checkpoint 2: "
                    f"A={judge_1v2['win_rate_a']:.4f}, "
                    f"B={judge_1v2['win_rate_b']:.4f}, "
                    f"tie={judge_1v2['tie_rate']:.4f}"
                ),
            ]
        )
    json_judge_1v2 = summary["judge"].get("json_checkpoint1_vs_checkpoint2")
    if json_judge_1v2:
        lines.extend(
            [
                (
                    f"- JSON judge win rate in Checkpoint 1 vs Checkpoint 2: "
                    f"A={json_judge_1v2['win_rate_a']:.4f}, "
                    f"B={json_judge_1v2['win_rate_b']:.4f}, "
                    f"tie={json_judge_1v2['tie_rate']:.4f}"
                ),
            ]
        )
    lines.extend(["", "## Category Deltas", ""])
    for category, values in summary["forgetting_analysis"]["category_deltas"].items():
        lines.append(
            f"- {category}: rougeL {values['rougeL_change']:+.4f}, "
            f"BERTScore F1 {values['bertscore_f1_change']:+.4f}, "
            f"completion {values['task_completion_change']:+.4f}"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    summary: dict[str, Any] = {"checkpoints": {}, "judge": {}, "forgetting_analysis": {}}

    for checkpoint_name, paths in CHECKPOINT_OUTPUTS.items():
        alpaca_path = resolve_path(config, paths["alpaca"])
        json_path = resolve_path(config, paths["json"])
        summary["checkpoints"][checkpoint_name] = {
            "alpaca": aggregate_alpaca_metrics(alpaca_path),
            "json": evaluate_json_predictions(
                predictions_path=json_path,
                references_path=resolve_path(config, config["data"]["json_eval_path"]),
            ),
        }

    for label, raw_path in (
        ("checkpoint0_vs_checkpoint1", args.judge_0v1),
        ("checkpoint1_vs_checkpoint2", args.judge_1v2),
        ("checkpoint0_vs_checkpoint2", args.judge_0v2),
        ("json_checkpoint0_vs_checkpoint1", args.json_judge_0v1),
        ("json_checkpoint1_vs_checkpoint2", args.json_judge_1v2),
        ("json_checkpoint0_vs_checkpoint2", args.json_judge_0v2),
    ):
        resolved = resolve_path(config, raw_path)
        if resolved.exists():
            summary["judge"][label] = summarize_judge_file(resolved)

    stage1_alpaca = summary["checkpoints"]["checkpoint_1_alpaca"]["alpaca"]
    stage2_alpaca = summary["checkpoints"]["checkpoint_2_teacher_json"]["alpaca"]
    summary["forgetting_analysis"] = {
        "alpaca_rougeL_change": metric_delta(stage1_alpaca, stage2_alpaca, "rougeL"),
        "alpaca_bertscore_f1_change": metric_delta(stage1_alpaca, stage2_alpaca, "bertscore_f1"),
        "alpaca_task_completion_change": metric_delta(stage1_alpaca, stage2_alpaca, "task_completion_rate"),
        "category_deltas": category_deltas(stage1_alpaca, stage2_alpaca),
    }

    output_json = resolve_path(config, args.output_json)
    write_json(output_json, summary)
    output_md = resolve_path(config, args.output_md)
    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_md.write_text(render_markdown(summary), encoding="utf-8")
    print({"output_json": str(output_json), "output_md": str(output_md)})


if __name__ == "__main__":
    main()
