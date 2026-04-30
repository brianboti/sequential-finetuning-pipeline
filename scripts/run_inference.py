from __future__ import annotations

import argparse

from assignment3.config import load_config, resolve_path, stage_settings
from assignment3.inference.generate import run_generation


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate model outputs for an evaluation suite.")
    parser.add_argument("--config", default="configs/experiment.yaml")
    parser.add_argument("--checkpoint", choices=["baseline", "stage1", "stage2"], required=True)
    parser.add_argument("--eval-suite", choices=["alpaca", "json"], required=True)
    return parser.parse_args()


def checkpoint_model(config: dict, checkpoint: str) -> str:
    if checkpoint == "baseline":
        return config["models"]["student_base"]
    if checkpoint == "stage1":
        return str(resolve_path(config, stage_settings(config, "stage1")["output_dir"]))
    return str(resolve_path(config, stage_settings(config, "stage2")["output_dir"]))


def eval_paths(config: dict, eval_suite: str, checkpoint: str) -> tuple[str, str]:
    checkpoint_dir = {
        "baseline": "baseline_outputs",
        "stage1": "checkpoint_1_outputs",
        "stage2": "checkpoint_2_outputs",
    }[checkpoint]
    if eval_suite == "alpaca":
        prompts = config["data"]["alpaca_eval_path"]
        output = f"artifacts/{checkpoint_dir}/alpaca_predictions.jsonl"
    else:
        prompts = config["data"]["json_eval_path"]
        output = f"artifacts/{checkpoint_dir}/json_predictions.jsonl"
    return prompts, output


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    prompts_path, output_path = eval_paths(config, args.eval_suite, args.checkpoint)
    result = run_generation(
        model_name_or_path=checkpoint_model(config, args.checkpoint),
        prompts_path=resolve_path(config, prompts_path),
        output_path=resolve_path(config, output_path),
        generation_config=config["generation"],
        prompt_template_path=resolve_path(config, config["prompts"]["student_inference"]),
    )
    print(result)


if __name__ == "__main__":
    main()
