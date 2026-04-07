# Data Layout

`data/raw/`
- Hand-authored seed prompts for the teacher-model JSON generation stage.

`data/processed/`
- Generated train splits for Alpaca and JSON Instruct training.

`data/eval/`
- Held-out evaluation sets used for checkpoint comparison.

The included `json_prompt_seed_examples.jsonl` is a tiny smoke-test seed file so the pipeline can be run locally with `--use-reference-output`. For the final assignment submission, expand this into the full benchmark size required by the brief.
