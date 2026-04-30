from __future__ import annotations

import argparse

from assignment3.config import load_config, resolve_path, stage_settings
from assignment3.training.qlora import run_qlora_stage


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Stage 1 Alpaca QLoRA fine-tuning.")
    parser.add_argument("--config", default="configs/experiment.yaml")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    stage_cfg = stage_settings(config, "stage1")
    metrics = run_qlora_stage(
        dataset_path=resolve_path(config, config["data"]["alpaca_train_path"]),
        base_model_name=config["models"]["student_base"],
        output_dir=resolve_path(config, stage_cfg["output_dir"]),
        lora_config=config["lora"],
        training_config=stage_cfg,
        prompt_template_path=resolve_path(config, config["prompts"]["sft_training"]),
    )
    print(metrics)


if __name__ == "__main__":
    main()
