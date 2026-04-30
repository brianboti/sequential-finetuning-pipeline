from __future__ import annotations

import argparse

from assignment3.config import load_config, resolve_path
from assignment3.data.json_seed_generator import generate_json_seed_rows
from assignment3.utils.io import write_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate a deterministic JSON seed dataset with train/eval splits.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Path to the generated JSONL file.",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Optional config to read default output path, split sizes, and seed from.",
    )
    parser.add_argument("--train-per-task", type=int, default=None)
    parser.add_argument("--eval-per-task", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output = args.output or "data/raw/json_prompt_seed_dataset.jsonl"
    train_per_task = args.train_per_task if args.train_per_task is not None else 200
    eval_per_task = args.eval_per_task if args.eval_per_task is not None else 20
    seed = args.seed if args.seed is not None else 42

    if args.config:
        config = load_config(args.config)
        data_cfg = config["data"]
        output = args.output or str(resolve_path(config, data_cfg["json_seed_prompts_path"]))
        train_per_task = (
            args.train_per_task
            if args.train_per_task is not None
            else int(data_cfg.get("json_train_per_task", train_per_task))
        )
        eval_per_task = (
            args.eval_per_task
            if args.eval_per_task is not None
            else int(data_cfg.get("json_eval_per_task", eval_per_task))
        )
        seed = args.seed if args.seed is not None else int(config["project"]["seed"])

    rows = generate_json_seed_rows(
        train_per_task=train_per_task,
        eval_per_task=eval_per_task,
        seed=seed,
    )
    write_jsonl(output, rows)
    print(
        {
            "output": output,
            "rows": len(rows),
            "train_rows": 5 * train_per_task,
            "eval_rows": 5 * eval_per_task,
        }
    )


if __name__ == "__main__":
    main()
