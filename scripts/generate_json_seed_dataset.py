from __future__ import annotations

import argparse

from assignment3.data.json_seed_generator import generate_json_seed_rows
from assignment3.utils.io import write_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate a deterministic JSON seed dataset with train/eval splits.",
    )
    parser.add_argument(
        "--output",
        default="data/raw/json_prompt_seed_dataset.jsonl",
        help="Path to the generated JSONL file.",
    )
    parser.add_argument("--train-per-task", type=int, default=50)
    parser.add_argument("--eval-per-task", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = generate_json_seed_rows(
        train_per_task=args.train_per_task,
        eval_per_task=args.eval_per_task,
        seed=args.seed,
    )
    write_jsonl(args.output, rows)
    print(
        {
            "output": args.output,
            "rows": len(rows),
            "train_rows": 5 * args.train_per_task,
            "eval_rows": 5 * args.eval_per_task,
        }
    )


if __name__ == "__main__":
    main()
