from __future__ import annotations

from pathlib import Path
from typing import Any

from assignment3.utils.io import read_jsonl, write_json, write_jsonl
from assignment3.utils.prompting import render_template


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


def build_generation_prompt(example: dict[str, Any]) -> str:
    chunks = [
        "### Instruction:",
        example["instruction"],
    ]
    if example.get("input"):
        chunks.extend(["", "### Input:", example["input"]])
    chunks.extend(["", "### Response:"])
    return "\n".join(chunks).strip()


def run_generation(
    model_name_or_path: str,
    prompts_path: str | Path,
    output_path: str | Path,
    generation_config: dict[str, Any],
    prompt_template_path: str | Path | None = None,
) -> dict[str, Any]:
    import torch
    from peft import PeftConfig, PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    rows = read_jsonl(prompts_path)
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_source(model_name_or_path), trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    torch_dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    if is_adapter_checkpoint(model_name_or_path):
        peft_config = PeftConfig.from_pretrained(model_name_or_path)
        base_model = AutoModelForCausalLM.from_pretrained(
            peft_config.base_model_name_or_path,
            trust_remote_code=True,
            device_map="auto",
            torch_dtype=torch_dtype,
        )
        model = PeftModel.from_pretrained(base_model, model_name_or_path)
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path,
            trust_remote_code=True,
            device_map="auto",
            torch_dtype=torch_dtype,
        )
    model.eval()
    target_device = getattr(model, "device", None)
    if target_device is None:
        target_device = next(model.parameters()).device

    predictions: list[dict[str, Any]] = []
    generation_kwargs: dict[str, Any] = {
        "max_new_tokens": int(generation_config["max_new_tokens"]),
        "do_sample": bool(generation_config.get("do_sample", False)),
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
    }
    if generation_kwargs["do_sample"]:
        generation_kwargs["temperature"] = float(generation_config.get("temperature", 0.7))
        generation_kwargs["top_p"] = float(generation_config.get("top_p", 1.0))
    for row in rows:
        if prompt_template_path is None:
            prompt = build_generation_prompt(row)
        else:
            prompt = render_template(prompt_template_path, {"example": row})
        encoded = tokenizer(prompt, return_tensors="pt").to(target_device)
        with torch.inference_mode():
            generated = model.generate(**encoded, **generation_kwargs)
        full_text = tokenizer.decode(generated[0], skip_special_tokens=True)
        prediction = full_text.split("### Response:", maxsplit=1)[-1].strip()
        predictions.append(
            {
                "prompt_id": row["prompt_id"],
                "instruction": row["instruction"],
                "input": row.get("input", ""),
                "category": row.get("category") or row.get("metadata", {}).get("category"),
                "task_type": row.get("task_type"),
                "schema": row.get("schema"),
                "reference_output": row.get("output", ""),
                "prediction": prediction,
                "metadata": row.get("metadata", {}),
            }
        )
    write_jsonl(output_path, predictions)
    metadata_path = Path(output_path).with_suffix(".metadata.json")
    write_json(
        metadata_path,
        {
            "model_name_or_path": model_name_or_path,
            "prompts_path": str(Path(prompts_path).resolve()),
            "output_path": str(Path(output_path).resolve()),
            "generation_config": generation_config,
            "prompt_template_path": str(prompt_template_path) if prompt_template_path else None,
            "num_predictions": len(predictions),
        },
    )
    return {"predictions": len(predictions), "output_path": str(Path(output_path).resolve())}
