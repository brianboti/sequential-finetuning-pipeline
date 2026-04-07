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
python scripts/build_json_instruct.py --config configs/experiment.yaml --use-reference-output
```

## How To Run

### 1. Prepare the Stage 1 Alpaca split

```bash
python scripts/prepare_alpaca.py --config configs/experiment.yaml
```

### 2. Build the Stage 2 JSON Instruct dataset

Teacher-backed run:

```bash
python scripts/build_json_instruct.py --config configs/experiment.yaml
```

Smoke-test run using the included sample outputs:

```bash
python scripts/build_json_instruct.py --config configs/experiment.yaml --use-reference-output
```

### 3. Train Stage 1

```bash
python scripts/train_stage1.py --config configs/experiment.yaml
```

### 4. Train Stage 2

```bash
python scripts/train_stage2.py --config configs/experiment.yaml
```

### 5. Run inference at each checkpoint

```bash
python scripts/run_inference.py --config configs/experiment.yaml --checkpoint baseline --eval-suite alpaca
python scripts/run_inference.py --config configs/experiment.yaml --checkpoint stage1 --eval-suite alpaca
python scripts/run_inference.py --config configs/experiment.yaml --checkpoint stage2 --eval-suite alpaca
python scripts/run_inference.py --config configs/experiment.yaml --checkpoint baseline --eval-suite json
python scripts/run_inference.py --config configs/experiment.yaml --checkpoint stage1 --eval-suite json
python scripts/run_inference.py --config configs/experiment.yaml --checkpoint stage2 --eval-suite json
```

### 6. Run pairwise judge comparisons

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

### 7. Aggregate metrics

```bash
python scripts/aggregate_results.py \
  --config configs/experiment.yaml \
  --alpaca-predictions artifacts/checkpoint_2_outputs/alpaca_predictions.jsonl \
  --json-predictions artifacts/checkpoint_2_outputs/json_predictions.jsonl \
  --judge-output artifacts/judge_scores/checkpoint1_vs_checkpoint2.jsonl \
  --output artifacts/summary/checkpoint2_summary.json
```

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

## Notes For Final Submission

- The included sample JSON seed file is intentionally tiny and only meant for smoke tests.
- Before your final submission, replace the sample prompts with the full training/evaluation sets required by the assignment.
- Populate `artifacts/` with real checkpoint outputs, judge scores, and training logs from your UTSA HPC runs.
- Update `REPORT.md` with your measured checkpoint results, forgetting analysis, and ablation study.
