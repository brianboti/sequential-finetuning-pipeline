from __future__ import annotations

import argparse

from assignment3.config import load_config, resolve_path
from assignment3.data.json_instruct import build_json_instruct_dataset
from assignment3.utils.io import write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create the teacher-generated JSON instruct dataset.")
    parser.add_argument("--config", default="configs/experiment.yaml")
    parser.add_argument("--max-examples", type=int, default=None)
    parser.add_argument(
        "--use-reference-output",
        action="store_true",
        help="Use the included reference JSON outputs instead of calling a teacher model.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    data_cfg = config["data"]
    stats = build_json_instruct_dataset(
        seed_prompts_path=resolve_path(config, data_cfg["json_seed_prompts_path"]),
        template_path=resolve_path(config, config["prompts"]["teacher_generation"]),
        train_path=resolve_path(config, data_cfg["json_train_path"]),
        eval_path=resolve_path(config, data_cfg["json_eval_path"]),
        teacher_model=config["models"]["teacher"],
        eval_size=int(data_cfg["json_eval_size"]),
        seed=int(config["project"]["seed"]),
        max_examples=args.max_examples,
        use_reference_output=args.use_reference_output,
    )
    write_json(resolve_path(config, "artifacts/summary/json_dataset_stats.json"), stats)
    print(stats)


if __name__ == "__main__":
    main()
