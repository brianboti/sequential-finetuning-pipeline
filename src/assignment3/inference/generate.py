from __future__ import annotations

from pathlib import Path
from typing import Any

from assignment3.utils.io import read_jsonl, write_jsonl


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
) -> dict[str, Any]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    rows = read_jsonl(prompts_path)
    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_name_or_path,
        trust_remote_code=True,
        device_map="auto",
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
    )

    predictions: list[dict[str, Any]] = []
    for row in rows:
        prompt = build_generation_prompt(row)
        encoded = tokenizer(prompt, return_tensors="pt").to(model.device)
        generated = model.generate(
            **encoded,
            max_new_tokens=int(generation_config["max_new_tokens"]),
            do_sample=bool(generation_config.get("do_sample", False)),
            temperature=float(generation_config.get("temperature", 0.0)),
            top_p=float(generation_config.get("top_p", 1.0)),
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
        full_text = tokenizer.decode(generated[0], skip_special_tokens=True)
        prediction = full_text.split("### Response:", maxsplit=1)[-1].strip()
        predictions.append(
            {
                "prompt_id": row["prompt_id"],
                "instruction": row["instruction"],
                "input": row.get("input", ""),
                "reference_output": row.get("output", ""),
                "prediction": prediction,
            }
        )
    write_jsonl(output_path, predictions)
    return {"predictions": len(predictions), "output_path": str(Path(output_path).resolve())}
