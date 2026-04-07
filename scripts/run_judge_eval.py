from __future__ import annotations

import argparse

from assignment3.config import load_config, resolve_path
from assignment3.evaluation.judge import run_pairwise_judge
from assignment3.utils.io import write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run pairwise judge evaluation.")
    parser.add_argument("--config", default="configs/experiment.yaml")
    parser.add_argument("--responses-a", required=True)
    parser.add_argument("--responses-b", required=True)
    parser.add_argument("--checkpoint-a", required=True)
    parser.add_argument("--checkpoint-b", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--summary-output", default=None)
    parser.add_argument("--seed", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    summary = run_pairwise_judge(
        template_path=resolve_path(config, config["prompts"]["judge_pairwise"]),
        model_name=config["models"]["judge"],
        responses_a_path=resolve_path(config, args.responses_a),
        responses_b_path=resolve_path(config, args.responses_b),
        checkpoint_a=args.checkpoint_a,
        checkpoint_b=args.checkpoint_b,
        output_path=resolve_path(config, args.output),
        seed=int(args.seed if args.seed is not None else config["project"]["seed"]),
    )
    if args.summary_output:
        write_json(resolve_path(config, args.summary_output), summary)
    print(summary)


if __name__ == "__main__":
    main()
