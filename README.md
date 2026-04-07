# Assignment 3: Small-Model Sequential Instruction Tuning + Judge Pipeline

This repository implements the two-stage post-training workflow required in Assignment 3 for LLM & Agentic Systems:

1. Stage 1 general instruction tuning on Alpaca-style data.
2. Stage 2 structured JSON imitation learning using teacher-generated outputs.
3. Evaluation at three checkpoints:
   - Checkpoint 0: untuned base model
   - Checkpoint 1: post-Alpaca tuning
   - Checkpoint 2: post-JSON tuning
4. Judge-based comparison plus automatic metrics and forgetting analysis.

The default configuration targets `microsoft/Phi-3.5-mini-instruct` as the student model and a strong `Llama-3.1-70B-Instruct`-class model for teacher generation and pairwise judging.

The repository now includes a deterministic full JSON benchmark seed file generator so the default config covers:

- 250 Stage 2 train prompts
- 100 held-out JSON eval prompts
- all five required structured-output task families
- explicit schemas and reference outputs for automatic evaluation

## Repository Structure

```text
configs/                  Experiment configuration
data/                     Raw prompts, processed training splits, eval sets
prompts/                  Editable teacher/judge/student prompt templates
scripts/                  Runnable entry points for the full pipeline
hpc/                      Example UTSA HPC batch scripts
src/assignment3/          Modular Python package
artifacts/                Generated outputs, logs, judge scores, summaries
REPORT.md                 Blog-style report draft
README.md                 Setup and reproduction guide
```

## Requirements

- Python 3.10+
- CUDA-capable GPU for QLoRA training
- Access to a strong teacher/judge model through an OpenAI-compatible endpoint
- Sufficient disk space for model checkpoints and generated artifacts

Install the environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

## Environment Variables

The JSON teacher-generation stage and the judge stage both use an OpenAI-compatible chat client:

```bash
export OPENAI_API_KEY=your_api_key
export OPENAI_BASE_URL=https://your-provider-endpoint/v1
```

If you want to run a smoke test without calling a teacher model, use:

```bash
python scripts/build_json_instruct.py --config configs/smoke_test.yaml --use-reference-output
```

## How To Run

### 1. Generate the full JSON benchmark seeds

```bash
python scripts/generate_json_seed_dataset.py --output data/raw/json_prompt_seed_dataset.jsonl
```

### 2. Prepare the Stage 1 Alpaca split

```bash
python scripts/prepare_alpaca.py --config configs/experiment.yaml
```

### 3. Build the Stage 2 JSON Instruct dataset

Teacher-backed run:

```bash
python scripts/build_json_instruct.py --config configs/experiment.yaml
```

Smoke-test run using the included sample outputs:

```bash
python scripts/build_json_instruct.py --config configs/smoke_test.yaml --use-reference-output
```

### 4. Train Stage 1

```bash
python scripts/train_stage1.py --config configs/experiment.yaml
```

### 5. Train Stage 2

```bash
python scripts/train_stage2.py --config configs/experiment.yaml
```

### 6. Run inference at each checkpoint

```bash
python scripts/run_inference.py --config configs/experiment.yaml --checkpoint baseline --eval-suite alpaca
python scripts/run_inference.py --config configs/experiment.yaml --checkpoint stage1 --eval-suite alpaca
python scripts/run_inference.py --config configs/experiment.yaml --checkpoint stage2 --eval-suite alpaca
python scripts/run_inference.py --config configs/experiment.yaml --checkpoint baseline --eval-suite json
python scripts/run_inference.py --config configs/experiment.yaml --checkpoint stage1 --eval-suite json
python scripts/run_inference.py --config configs/experiment.yaml --checkpoint stage2 --eval-suite json
```

### 7. Run pairwise judge comparisons

Checkpoint 0 vs 1:

```bash
python scripts/run_judge_eval.py \
  --config configs/experiment.yaml \
  --responses-a artifacts/baseline_outputs/alpaca_predictions.jsonl \
  --responses-b artifacts/checkpoint_1_outputs/alpaca_predictions.jsonl \
  --checkpoint-a checkpoint_0_base \
  --checkpoint-b checkpoint_1_alpaca \
  --output artifacts/judge_scores/checkpoint0_vs_checkpoint1.jsonl \
  --summary-output artifacts/summary/checkpoint0_vs_checkpoint1_summary.json
```

Checkpoint 1 vs 2:

```bash
python scripts/run_judge_eval.py \
  --config configs/experiment.yaml \
  --responses-a artifacts/checkpoint_1_outputs/alpaca_predictions.jsonl \
  --responses-b artifacts/checkpoint_2_outputs/alpaca_predictions.jsonl \
  --checkpoint-a checkpoint_1_alpaca \
  --checkpoint-b checkpoint_2_teacher_json \
  --output artifacts/judge_scores/checkpoint1_vs_checkpoint2.jsonl \
  --summary-output artifacts/summary/checkpoint1_vs_checkpoint2_summary.json
```

Optional Checkpoint 0 vs 2:

```bash
python scripts/run_judge_eval.py \
  --config configs/experiment.yaml \
  --responses-a artifacts/baseline_outputs/alpaca_predictions.jsonl \
  --responses-b artifacts/checkpoint_2_outputs/alpaca_predictions.jsonl \
  --checkpoint-a checkpoint_0_base \
  --checkpoint-b checkpoint_2_teacher_json \
  --output artifacts/judge_scores/checkpoint0_vs_checkpoint2.jsonl \
  --summary-output artifacts/summary/checkpoint0_vs_checkpoint2_summary.json
```

### 8. Aggregate per-checkpoint metrics

Checkpoint 1 summary:

```bash
python scripts/aggregate_results.py \
  --config configs/experiment.yaml \
  --alpaca-predictions artifacts/checkpoint_1_outputs/alpaca_predictions.jsonl \
  --json-predictions artifacts/checkpoint_1_outputs/json_predictions.jsonl \
  --judge-output artifacts/judge_scores/checkpoint0_vs_checkpoint1.jsonl \
  --output artifacts/summary/checkpoint1_summary.json
```

Checkpoint 2 summary:

```bash
python scripts/aggregate_results.py \
  --config configs/experiment.yaml \
  --alpaca-predictions artifacts/checkpoint_2_outputs/alpaca_predictions.jsonl \
  --json-predictions artifacts/checkpoint_2_outputs/json_predictions.jsonl \
  --judge-output artifacts/judge_scores/checkpoint1_vs_checkpoint2.jsonl \
  --output artifacts/summary/checkpoint2_summary.json
```

### 9. Build the final three-checkpoint report summary

```bash
python scripts/build_three_checkpoint_summary.py --config configs/experiment.yaml
```

This writes:

- `artifacts/summary/three_checkpoint_summary.json`
- `artifacts/summary/three_checkpoint_summary.md`

The Markdown file is designed to be pasted directly into `REPORT.md`.

## UTSA HPC Batch Scripts

Example job files are included in:

- `hpc/stage1_train.sbatch`
- `hpc/stage2_train.sbatch`
- `hpc/eval.sbatch`

Update partition names, module names, wall-clock time, and environment activation commands to match your UTSA HPC allocation before submission.

## Configuration

All experiment settings live in `configs/experiment.yaml`, including:

- model names
- learning rate per stage
- LoRA rank/alpha/dropout
- max sequence length
- batch size and gradient accumulation
- evaluation file paths
- prompt template paths

Additional configs are included for convenience:

- `configs/smoke_test.yaml` for tiny local reference-output runs
- `configs/ablations/stage2_lr_2e5.yaml`
- `configs/ablations/stage2_lr_5e6.yaml`
- `configs/ablations/stage2_epochs_1.yaml`

## Evaluation Notes

- Judge comparisons randomize response order before prompting the judge and then map the result back to the original checkpoint ordering.
- JSON metrics are reported overall and per task type.
- Alpaca metrics are reported overall and, when categories are available, by prompt category for forgetting analysis.

## Notes For Final Submission

- The included `data/raw/json_prompt_seed_examples.jsonl` file is intentionally tiny and only meant for smoke tests.
- The default config points to `data/raw/json_prompt_seed_dataset.jsonl`, which is the full deterministic benchmark generated by `scripts/generate_json_seed_dataset.py`.
- Populate `artifacts/` with real checkpoint outputs, judge scores, and training logs from your UTSA HPC runs.
- Update `REPORT.md` with your measured checkpoint results, forgetting analysis, and ablation study.
