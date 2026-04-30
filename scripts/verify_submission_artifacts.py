from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]


EXPECTED_JSONL_COUNTS = {
    "artifacts/baseline_outputs/alpaca_predictions.jsonl": 150,
    "artifacts/checkpoint_1_outputs/alpaca_predictions.jsonl": 150,
    "artifacts/checkpoint_2_outputs/alpaca_predictions.jsonl": 150,
    "artifacts/baseline_outputs/json_predictions.jsonl": 100,
    "artifacts/checkpoint_1_outputs/json_predictions.jsonl": 100,
    "artifacts/checkpoint_2_outputs/json_predictions.jsonl": 100,
    "artifacts/judge_scores/checkpoint0_vs_checkpoint1.jsonl": 142,
    "artifacts/judge_scores/checkpoint1_vs_checkpoint2.jsonl": 145,
    "artifacts/judge_scores/checkpoint0_vs_checkpoint2.jsonl": 137,
    "artifacts/judge_scores/json_checkpoint0_vs_checkpoint1.jsonl": 100,
    "artifacts/judge_scores/json_checkpoint1_vs_checkpoint2.jsonl": 100,
    "artifacts/judge_scores/json_checkpoint0_vs_checkpoint2.jsonl": 100,
}

REQUIRED_ARTIFACTS = [
    "artifacts/summary/checkpoint_comparison_table.csv",
    "artifacts/summary/json_metrics_table.csv",
    "artifacts/summary/metrics_summary.csv",
    "artifacts/summary/json_eval_summary.csv",
    "artifacts/summary/three_checkpoint_summary.json",
    "artifacts/summary/three_checkpoint_summary.md",
    "artifacts/summary/qualitative_examples.md",
    "artifacts/summary/loss_curves.png",
    "artifacts/summary/forgetting_curve.png",
    "artifacts/training_logs/stage1_train.log",
    "artifacts/training_logs/stage2_train.log",
    "artifacts/training_logs/slurm_stage1.out",
    "artifacts/training_logs/slurm_stage2.out",
    "artifacts/checkpoint_1_outputs/checkpoint_manifest.json",
    "artifacts/checkpoint_2_outputs/checkpoint_manifest.json",
]

REPORT_REQUIRED_SECTIONS = [
    "## 1. Methodology",
    "### Three-Checkpoint Comparison",
    "### JSON Evaluation",
    "### Ablation Study",
    "### Forgetting vs Retention",
    "## 4. Prompt Engineering",
    "## Appendix A: Prompt Templates",
]


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def read_json(path: str) -> Any:
    with (ROOT / path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def jsonl_count(path: str) -> int:
    count = 0
    with (ROOT / path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise RuntimeError(f"Invalid JSONL at {path}:{line_number}") from exc
            count += 1
    return count


def validate_counts() -> dict[str, int]:
    observed: dict[str, int] = {}
    for path, expected in EXPECTED_JSONL_COUNTS.items():
        require((ROOT / path).exists(), f"Missing JSONL artifact: {path}")
        observed[path] = jsonl_count(path)
        require(observed[path] == expected, f"{path} has {observed[path]} rows; expected {expected}.")
    return observed


def validate_required_artifacts() -> None:
    missing = [path for path in REQUIRED_ARTIFACTS if not (ROOT / path).exists()]
    require(not missing, f"Missing required artifacts: {missing}")
    for path in REQUIRED_ARTIFACTS:
        require((ROOT / path).stat().st_size > 0, f"Artifact is empty: {path}")


def validate_report() -> None:
    report = (ROOT / "REPORT.md").read_text(encoding="utf-8")
    missing = [section for section in REPORT_REQUIRED_SECTIONS if section not in report]
    require(not missing, f"REPORT.md missing sections: {missing}")
    forbidden = ["TODO", "TBD", "placeholder"]
    hits = [word for word in forbidden if word.lower() in report.lower()]
    require(not hits, f"REPORT.md still contains placeholder words: {hits}")


def validate_summary_metrics() -> dict[str, Any]:
    summary = read_json("artifacts/summary/three_checkpoint_summary.json")
    ckpt2 = summary["checkpoints"]["checkpoint_2_teacher_json"]
    require(ckpt2["alpaca"]["rougeL"] >= 0.28, "Checkpoint 2 Alpaca ROUGE-L is unexpectedly low.")
    require(ckpt2["json"]["json_validity_rate"] >= 0.50, "Checkpoint 2 JSON validity is unexpectedly low.")
    forgetting = summary["forgetting_analysis"]
    require(forgetting["alpaca_rougeL_change"] >= 0.0, "Forgetting analysis should not show ROUGE-L regression.")
    return {
        "checkpoint_2_rougeL": ckpt2["alpaca"]["rougeL"],
        "checkpoint_2_json_validity": ckpt2["json"]["json_validity_rate"],
        "stage1_to_stage2_rougeL_delta": forgetting["alpaca_rougeL_change"],
    }


def main() -> None:
    try:
        validate_required_artifacts()
        counts = validate_counts()
        validate_report()
        metrics = validate_summary_metrics()
    except RuntimeError as exc:
        print({"status": "failed", "error": str(exc)})
        sys.exit(1)

    print(
        {
            "status": "ok",
            "jsonl_counts": counts,
            "metrics": metrics,
        }
    )


if __name__ == "__main__":
    main()
