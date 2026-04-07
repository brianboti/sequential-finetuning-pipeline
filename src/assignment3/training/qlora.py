from __future__ import annotations

from pathlib import Path
from typing import Any

from assignment3.data.alpaca import format_sft_text
from assignment3.utils.io import read_jsonl, write_json


def load_training_rows(path: str | Path) -> list[dict[str, Any]]:
    rows = read_jsonl(path)
    return rows


def is_adapter_checkpoint(model_name_or_path: str | Path) -> bool:
    path = Path(model_name_or_path)
    return path.exists() and (path / "adapter_config.json").exists()


def run_qlora_stage(
    dataset_path: str | Path,
    base_model_name: str,
    output_dir: str | Path,
    lora_config: dict[str, Any],
    training_config: dict[str, Any],
) -> dict[str, Any]:
    import torch
    from datasets import Dataset
    from peft import LoraConfig, PeftConfig, PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer

    rows = load_training_rows(dataset_path)
    dataset = Dataset.from_list([{"text": format_sft_text(row)} for row in rows])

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
    tokenizer = AutoTokenizer.from_pretrained(base_model_name, trust_remote_code=True)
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
            max_seq_length=int(training_config["max_seq_length"]),
            bf16=bool(training_config.get("bf16", True)),
            gradient_checkpointing=bool(training_config.get("gradient_checkpointing", True)),
            report_to=list(training_config.get("report_to", [])),
        ),
        dataset_text_field="text",
    )
    train_result = trainer.train()
    trainer.model.save_pretrained(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    metrics = dict(train_result.metrics)
    metrics["train_examples"] = len(rows)
    metrics["base_model_name"] = base_model_name
    metrics["continued_from_adapter"] = continuing_from_adapter
    metrics["output_dir"] = str(Path(output_dir).resolve())
    write_json(Path(output_dir) / "train_metrics.json", metrics)
    return metrics
