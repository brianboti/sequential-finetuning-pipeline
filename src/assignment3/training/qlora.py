from __future__ import annotations

import random
from pathlib import Path
from typing import Any

from assignment3.data.alpaca import format_sft_text
from assignment3.utils.io import read_jsonl, write_json
from assignment3.utils.prompting import render_template


def load_training_rows(path: str | Path) -> list[dict[str, Any]]:
    rows = read_jsonl(path)
    return rows


def select_training_rows(rows: list[dict[str, Any]], training_config: dict[str, Any]) -> list[dict[str, Any]]:
    selected = list(rows)
    seed = int(training_config.get("seed", 42))
    train_fraction = training_config.get("train_fraction")
    if train_fraction is not None:
        fraction = float(train_fraction)
        if not 0 < fraction <= 1:
            raise ValueError("training.train_fraction must be in the interval (0, 1].")
        random.Random(seed).shuffle(selected)
        selected = selected[: max(1, int(len(selected) * fraction))]

    max_train_examples = training_config.get("max_train_examples")
    if max_train_examples is not None:
        selected = selected[: max(1, int(max_train_examples))]
    return selected


def is_adapter_checkpoint(model_name_or_path: str | Path) -> bool:
    path = Path(model_name_or_path)
    return path.exists() and (path / "adapter_config.json").exists()


def tokenizer_source(model_name_or_path: str | Path) -> str:
    if is_adapter_checkpoint(model_name_or_path):
        from peft import PeftConfig

        adapter_path = Path(model_name_or_path)
        if (adapter_path / "tokenizer_config.json").exists():
            return str(adapter_path)
        return str(PeftConfig.from_pretrained(model_name_or_path).base_model_name_or_path)
    return str(model_name_or_path)


def run_qlora_stage(
    dataset_path: str | Path,
    base_model_name: str,
    output_dir: str | Path,
    lora_config: dict[str, Any],
    training_config: dict[str, Any],
    prompt_template_path: str | Path | None = None,
) -> dict[str, Any]:
    import torch
    from datasets import Dataset
    from peft import LoraConfig, PeftConfig, PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer

    source_rows = load_training_rows(dataset_path)
    rows = select_training_rows(source_rows, training_config)
    if prompt_template_path is None:
        texts = [format_sft_text(row) for row in rows]
    else:
        texts = [render_template(prompt_template_path, {"example": row}) for row in rows]
    dataset = Dataset.from_list([{"text": text} for text in texts])

    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    continuing_from_adapter = is_adapter_checkpoint(base_model_name)
    if continuing_from_adapter:
        peft_checkpoint = PeftConfig.from_pretrained(base_model_name)
        base_model = AutoModelForCausalLM.from_pretrained(
            peft_checkpoint.base_model_name_or_path,
            trust_remote_code=True,
            device_map="auto",
            quantization_config=quantization_config,
        )
        model = PeftModel.from_pretrained(
            base_model,
            base_model_name,
            is_trainable=True,
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            base_model_name,
            trust_remote_code=True,
            device_map="auto",
            quantization_config=quantization_config,
        )
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_source(base_model_name), trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    if bool(training_config.get("gradient_checkpointing", True)):
        model.config.use_cache = False

    peft_config = None
    if not continuing_from_adapter:
        peft_config = LoraConfig(
            r=lora_config["r"],
            lora_alpha=lora_config["alpha"],
            lora_dropout=lora_config["dropout"],
            target_modules=lora_config["target_modules"],
            bias="none",
            task_type="CAUSAL_LM",
        )
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        peft_config=peft_config,
        args=SFTConfig(
            output_dir=str(output_dir),
            learning_rate=float(training_config["learning_rate"]),
            num_train_epochs=int(training_config["num_train_epochs"]),
            per_device_train_batch_size=int(training_config["per_device_train_batch_size"]),
            gradient_accumulation_steps=int(training_config["gradient_accumulation_steps"]),
            logging_steps=int(training_config.get("logging_steps", 10)),
            save_steps=int(training_config.get("save_steps", 100)),
            save_total_limit=int(training_config.get("save_total_limit", 2)),
            max_seq_length=int(training_config["max_seq_length"]),
            warmup_ratio=float(training_config.get("warmup_ratio", 0.0)),
            lr_scheduler_type=str(training_config.get("lr_scheduler_type", "linear")),
            optim=str(training_config.get("optim", "paged_adamw_8bit")),
            bf16=bool(training_config.get("bf16", True)),
            gradient_checkpointing=bool(training_config.get("gradient_checkpointing", True)),
            gradient_checkpointing_kwargs={"use_reentrant": False},
            report_to=list(training_config.get("report_to", [])),
        ),
        dataset_text_field="text",
    )
    train_result = trainer.train()
    trainer.model.save_pretrained(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    metrics = dict(train_result.metrics)
    metrics["source_train_examples"] = len(source_rows)
    metrics["train_examples"] = len(rows)
    metrics["train_fraction"] = training_config.get("train_fraction")
    metrics["max_train_examples"] = training_config.get("max_train_examples")
    metrics["base_model_name"] = base_model_name
    metrics["continued_from_adapter"] = continuing_from_adapter
    metrics["output_dir"] = str(Path(output_dir).resolve())
    metrics["lora_config"] = lora_config
    metrics["training_config"] = training_config
    metrics["prompt_template_path"] = str(prompt_template_path) if prompt_template_path else None
    write_json(Path(output_dir) / "train_metrics.json", metrics)
    return metrics
