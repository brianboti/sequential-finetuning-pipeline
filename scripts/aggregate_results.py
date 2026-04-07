from __future__ import annotations

import argparse

from assignment3.config import load_config, resolve_path
from assignment3.evaluation.aggregate import aggregate_alpaca_metrics, combine_experiment_results
from assignment3.evaluation.json_metrics import evaluate_json_predictions
from assignment3.utils.io import read_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Aggregate automatic and judge evaluation results.")
    parser.add_argument("--config", default="configs/experiment.yaml")
    parser.add_argument("--alpaca-predictions", required=True)
    parser.add_argument("--json-predictions", required=True)
    parser.add_argument("--judge-output", required=True)
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)

    alpaca_metrics_path = resolve_path(config, "artifacts/summary/alpaca_metrics.json")
    json_metrics_path = resolve_path(config, "artifacts/summary/json_metrics.json")

    aggregate_alpaca_metrics(
        predictions_path=resolve_path(config, args.alpaca_predictions),
        output_path=alpaca_metrics_path,
    )
    evaluate_json_predictions(
        predictions_path=resolve_path(config, args.json_predictions),
        references_path=resolve_path(config, config["data"]["json_eval_path"]),
        output_path=json_metrics_path,
    )
    judge_rows = read_jsonl(resolve_path(config, args.judge_output))
    judge_summary = {
        "num_examples": len(judge_rows),
        "wins_a": sum(1 for row in judge_rows if row.get("winner") == "A"),
        "wins_b": sum(1 for row in judge_rows if row.get("winner") == "B"),
        "ties": sum(1 for row in judge_rows if row.get("winner") == "tie"),
    }
    summary = combine_experiment_results(
        alpaca_metrics_path=alpaca_metrics_path,
        json_metrics_path=json_metrics_path,
        judge_summary=judge_summary,
        output_path=resolve_path(config, args.output),
    )
    print(summary)


if __name__ == "__main__":
    main()
