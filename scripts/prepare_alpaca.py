from __future__ import annotations

import argparse

from assignment3.config import load_config, resolve_path
from assignment3.data.alpaca import prepare_alpaca_dataset
from assignment3.utils.io import write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare Alpaca-style train/eval splits.")
    parser.add_argument("--config", default="configs/experiment.yaml")
    parser.add_argument("--max-examples", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    data_cfg = config["data"]
    project_cfg = config["project"]

    stats = prepare_alpaca_dataset(
        source=data_cfg["alpaca_source"],
        split=data_cfg.get("alpaca_source_split", "train"),
        train_path=resolve_path(config, data_cfg["alpaca_train_path"]),
        eval_path=resolve_path(config, data_cfg["alpaca_eval_path"]),
        eval_size=int(data_cfg["alpaca_eval_size"]),
        seed=int(project_cfg["seed"]),
        max_examples=args.max_examples,
    )
    write_json(resolve_path(config, "artifacts/summary/alpaca_prep_stats.json"), stats)
    print(stats)


if __name__ == "__main__":
    main()
