from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from assignment3.config import load_config, resolve_path


REQUIRED_JSON_TASK_TYPES = {
    "json_extraction",
    "schema_constrained_generation",
    "exact_label_classification",
    "json_repair",
    "tool_call_argument_generation",
}


REQUIRED_FILES = [
    "README.md",
    "REPORT.md",
    "requirements.txt",
    "configs/experiment.yaml",
    "prompts/sft_training_example.jinja2",
    "prompts/student_inference.jinja2",
    "prompts/teacher_json_generation.jinja2",
    "prompts/judge_pairwise.jinja2",
    "prompts/student_formatting_system.txt",
    "scripts/prepare_alpaca.py",
    "scripts/generate_json_seed_dataset.py",
    "scripts/build_json_instruct.py",
    "scripts/train_stage1.py",
    "scripts/train_stage2.py",
    "scripts/run_inference.py",
    "scripts/run_judge_eval.py",
    "scripts/aggregate_results.py",
    "scripts/build_three_checkpoint_summary.py",
    "scripts/select_qualitative_examples.py",
    "configs/ablations/stage2_epochs_1.yaml",
    "configs/ablations/stage2_lr_1e5.yaml",
    "configs/ablations/stage2_lr_2e5.yaml",
    "configs/ablations/stage2_lr_5e6.yaml",
    "configs/ablations/stage2_data_50pct.yaml",
    "hpc/stage1_train.sbatch",
    "hpc/stage2_train.sbatch",
    "hpc/eval.sbatch",
    "SUBMISSION_CHECKLIST.md",
    "scripts/verify_submission_artifacts.py",
    "artifacts/baseline_outputs/.gitkeep",
    "artifacts/checkpoint_1_outputs/.gitkeep",
    "artifacts/checkpoint_2_outputs/.gitkeep",
    "artifacts/judge_scores/.gitkeep",
    "artifacts/training_logs/.gitkeep",
]

FORBIDDEN_ASSIGNMENT4_PATH_PARTS = (
    "assignment4",
    "rag_text",
    "chroma_text",
    "run_part1.py",
    "run_part2.py",
    "validate_assignment4.py",
    "verify_assignment4_results.py",
)

FORBIDDEN_ASSIGNMENT4_TEXT = (
    "Assignment 4",
    "assignment4",
    "Track A",
    "rag_text",
    "chroma_text",
)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                rows.append(json.loads(stripped))
            except json.JSONDecodeError as exc:
                raise RuntimeError(f"Invalid JSONL at {path}:{line_number}") from exc
    return rows


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def validate_required_files() -> None:
    missing = [path for path in REQUIRED_FILES if not (ROOT / path).exists()]
    require(not missing, f"Missing required files: {missing}")


def validate_assignment3_only() -> None:
    paths = [
        path
        for path in ROOT.rglob("*")
        if ".git" not in path.parts and ".venv" not in path.parts and path.is_file()
    ]
    forbidden_paths = [
        str(path.relative_to(ROOT))
        for path in paths
        if any(part in str(path.relative_to(ROOT)) for part in FORBIDDEN_ASSIGNMENT4_PATH_PARTS)
    ]
    require(not forbidden_paths, f"Found Assignment 4-only paths in Assignment 3 repo: {forbidden_paths}")

    searchable_suffixes = {".md", ".py", ".yaml", ".yml", ".toml", ".txt"}
    forbidden_text_hits: list[str] = []
    for path in paths:
        if path == Path(__file__).resolve():
            continue
        if path.suffix not in searchable_suffixes:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        if any(fragment in text for fragment in FORBIDDEN_ASSIGNMENT4_TEXT):
            forbidden_text_hits.append(str(path.relative_to(ROOT)))
    require(not forbidden_text_hits, f"Found Assignment 4 references in text files: {forbidden_text_hits}")


def validate_config(config: dict[str, Any]) -> None:
    require(config["models"]["student_base"], "Config must define a student model.")
    require(config["models"]["teacher"], "Config must define a teacher model.")
    require(config["models"]["judge"], "Config must define a judge model.")
    require(int(config["data"]["alpaca_eval_size"]) >= 100, "Alpaca eval size must be at least 100.")
    require(int(config["data"]["json_eval_size"]) >= 100, "JSON eval size must be at least 100.")
    require(int(config["data"].get("json_train_per_task", 0)) >= 100, "JSON training set should have at least 100 prompts per task type.")
    require(int(config["lora"]["r"]) > 0, "LoRA rank must be positive.")
    require(int(config["lora"]["alpha"]) > 0, "LoRA alpha must be positive.")
    require(config["lora"]["target_modules"], "LoRA target modules must be configured.")
    for stage_name in ("stage1", "stage2"):
        stage = config["training"][stage_name]
        require(float(stage["learning_rate"]) > 0, f"{stage_name} learning rate must be positive.")
        require(int(stage["num_train_epochs"]) >= 1, f"{stage_name} must run for at least one epoch.")
        require(int(stage["max_seq_length"]) >= 512, f"{stage_name} max sequence length looks too small.")
        require(float(stage.get("warmup_ratio", 0.0)) >= 0.0, f"{stage_name} warmup ratio must be non-negative.")
        require(stage.get("lr_scheduler_type"), f"{stage_name} scheduler must be configured.")


def validate_json_seed_dataset(config: dict[str, Any]) -> dict[str, Any]:
    seed_path = resolve_path(config, config["data"]["json_seed_prompts_path"])
    require(seed_path.exists(), f"JSON seed dataset missing: {seed_path}")
    rows = read_jsonl(seed_path)
    require(rows, f"JSON seed dataset is empty: {seed_path}")

    task_counts = Counter(str(row.get("task_type", "")) for row in rows)
    split_counts = Counter(str(row.get("split", "")) for row in rows)
    missing_types = sorted(REQUIRED_JSON_TASK_TYPES - set(task_counts))
    require(not missing_types, f"JSON seed dataset is missing task types: {missing_types}")
    require(split_counts["eval"] >= 100, "JSON seed dataset must contain at least 100 eval prompts.")
    require(split_counts["train"] > split_counts["eval"], "JSON seed dataset should have more train prompts than eval prompts.")

    for row in rows:
        require(row.get("instruction"), f"Missing instruction in {row.get('prompt_id')}")
        require("reference_output" in row, f"Missing reference output in {row.get('prompt_id')}")
        try:
            json.loads(row["reference_output"])
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"Invalid reference JSON in {row.get('prompt_id')}") from exc

    return {
        "seed_rows": len(rows),
        "split_counts": dict(split_counts),
        "task_counts": dict(task_counts),
    }


def validate_prompt_templates(config: dict[str, Any]) -> None:
    for prompt_name, prompt_path in config["prompts"].items():
        path = resolve_path(config, prompt_path)
        require(path.exists(), f"Missing prompt template for {prompt_name}: {path}")
        require(path.read_text(encoding="utf-8").strip(), f"Prompt template is empty: {path}")


def main() -> None:
    config = load_config("configs/experiment.yaml")
    validate_assignment3_only()
    validate_required_files()
    validate_config(config)
    validate_prompt_templates(config)
    seed_summary = validate_json_seed_dataset(config)
    print(
        {
            "assignment": "Assignment 3",
            "student_model": config["models"]["student_base"],
            "teacher_model": config["models"]["teacher"],
            "judge_model": config["models"]["judge"],
            **seed_summary,
            "status": "ok",
        }
    )


if __name__ == "__main__":
    main()
