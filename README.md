# Assignment 3: Sequential Instruction Tuning + Judge Pipeline

This repository is the Assignment 3 submission for LLM & Agentic Systems: a two-stage post-training pipeline for a small LLM, followed by automatic metrics, pairwise judge evaluation, and forgetting analysis.

The active assignment question is:

> If a small model is first fine-tuned on Alpaca-style instruction data and then continued on teacher-generated JSON instruction data, does it gain structured-output reliability while preserving general instruction-following ability?

## What This Repo Implements

1. Stage 1 Alpaca-style instruction tuning with QLoRA.
2. Stage 2 JSON-structured imitation learning from a stronger teacher model.
3. Inference at three checkpoints:
   - Checkpoint 0: untuned base model
   - Checkpoint 1: after Alpaca tuning
   - Checkpoint 2: after JSON imitation tuning
4. Alpaca evaluation with ROUGE, BERTScore, completion rate, length statistics, and pairwise judge comparison.
5. JSON evaluation with validity, schema compliance, exact match, field-level F1, error taxonomy, and per-task breakdowns.
6. Forgetting analysis comparing Checkpoint 1 against Checkpoint 2.

The default student model is `microsoft/Phi-3.5-mini-instruct`, selected because it is small enough for practical QLoRA training on a single GPU while still strong enough for meaningful post-training experiments.

## Results At A Glance

| Metric | Base | Stage 1 Alpaca | Stage 2 JSON |
| --- | ---: | ---: | ---: |
| Alpaca ROUGE-L | 0.2788 | 0.2796 | 0.2825 |
| Alpaca BERTScore F1 | 0.8229 | 0.8225 | 0.8232 |
| Alpaca completion rate | 94.0% | 94.0% | 93.3% |
| JSON validity | 48.0% | 58.0% | 56.0% |
| JSON schema compliance | 45.0% | 53.0% | 51.0% |
| JSON exact match | 11.0% | 12.0% | 12.0% |

Headline finding: Stage 2 does not cause catastrophic forgetting. From Checkpoint 1 to Checkpoint 2, Alpaca ROUGE-L increases by +0.003 and the direct judge comparison favors Checkpoint 2 over Checkpoint 1 at 24.1% vs 17.9%, with 57.9% ties.

## Repository Map

```text
configs/experiment.yaml              Main Assignment 3 experiment config
configs/smoke_test.yaml              Tiny local smoke-test config
configs/ablations/                   Stage 2 ablation configs
data/raw/                            JSON seed prompts
data/processed/                      Generated train splits
data/eval/                           Held-out eval splits
prompts/                             Editable teacher, student, and judge prompts
scripts/prepare_alpaca.py            Alpaca data preparation
scripts/generate_json_seed_dataset.py
                                     Deterministic JSON seed benchmark generator
scripts/build_json_instruct.py       Teacher-generation JSON dataset builder
scripts/train_stage1.py              Stage 1 QLoRA training
scripts/train_stage2.py              Stage 2 continued QLoRA training
scripts/run_inference.py             Checkpoint inference
scripts/run_judge_eval.py            Pairwise judge evaluation
scripts/aggregate_results.py         Metric aggregation
scripts/build_three_checkpoint_summary.py
                                     Final table and forgetting summary builder
scripts/select_qualitative_examples.py
                                     Report-ready qualitative examples
scripts/validate_assignment3.py      Static submission validator
scripts/verify_submission_artifacts.py
                                     Final artifact/count verifier
src/assignment3/                     Modular implementation package
hpc/                                 UTSA-style Slurm scripts
artifacts/                           Output location for predictions, logs, summaries
REPORT.md                            Blog-style report template
SUBMISSION_CHECKLIST.md              Rubric-to-file checklist
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

Teacher generation and judge evaluation use an OpenAI-compatible endpoint. The code accepts either `OPENAI_BASE_URL` or `UTSA_BASE_URL`:

```bash
export OPENAI_API_KEY=your_api_key
export UTSA_BASE_URL=https://your-provider-endpoint/v1
```

If no teacher endpoint is available, use the smoke-test path with reference outputs:

```bash
python scripts/build_json_instruct.py --config configs/smoke_test.yaml --use-reference-output
```

## Reproduce The Pipeline

Generate the full JSON seed benchmark. The default config creates 1,000 Stage 2 train prompts and 100 held-out JSON eval prompts:

```bash
python scripts/generate_json_seed_dataset.py --config configs/experiment.yaml
```

Prepare Alpaca train/eval splits:

```bash
python scripts/prepare_alpaca.py --config configs/experiment.yaml
```

Build the teacher-generated JSON instruction dataset:

```bash
python scripts/build_json_instruct.py --config configs/experiment.yaml
```

Train Stage 1:

```bash
python scripts/train_stage1.py --config configs/experiment.yaml
```

Train Stage 2 from the Stage 1 adapter:

```bash
python scripts/train_stage2.py --config configs/experiment.yaml
```

Run inference for both eval suites at all three checkpoints:

```bash
python scripts/run_inference.py --config configs/experiment.yaml --checkpoint baseline --eval-suite alpaca
python scripts/run_inference.py --config configs/experiment.yaml --checkpoint stage1 --eval-suite alpaca
python scripts/run_inference.py --config configs/experiment.yaml --checkpoint stage2 --eval-suite alpaca
python scripts/run_inference.py --config configs/experiment.yaml --checkpoint baseline --eval-suite json
python scripts/run_inference.py --config configs/experiment.yaml --checkpoint stage1 --eval-suite json
python scripts/run_inference.py --config configs/experiment.yaml --checkpoint stage2 --eval-suite json
```

Run pairwise judge comparisons:

```bash
python scripts/run_judge_eval.py \
  --config configs/experiment.yaml \
  --responses-a artifacts/baseline_outputs/alpaca_predictions.jsonl \
  --responses-b artifacts/checkpoint_1_outputs/alpaca_predictions.jsonl \
  --checkpoint-a checkpoint_0_base \
  --checkpoint-b checkpoint_1_alpaca \
  --output artifacts/judge_scores/checkpoint0_vs_checkpoint1.jsonl \
  --summary-output artifacts/summary/checkpoint0_vs_checkpoint1_summary.json

python scripts/run_judge_eval.py \
  --config configs/experiment.yaml \
  --responses-a artifacts/checkpoint_1_outputs/alpaca_predictions.jsonl \
  --responses-b artifacts/checkpoint_2_outputs/alpaca_predictions.jsonl \
  --checkpoint-a checkpoint_1_alpaca \
  --checkpoint-b checkpoint_2_teacher_json \
  --output artifacts/judge_scores/checkpoint1_vs_checkpoint2.jsonl \
  --summary-output artifacts/summary/checkpoint1_vs_checkpoint2_summary.json
```

Run the same judge protocol on JSON predictions for qualitative structured-output scoring:

```bash
python scripts/run_judge_eval.py \
  --config configs/experiment.yaml \
  --responses-a artifacts/checkpoint_1_outputs/json_predictions.jsonl \
  --responses-b artifacts/checkpoint_2_outputs/json_predictions.jsonl \
  --checkpoint-a checkpoint_1_alpaca \
  --checkpoint-b checkpoint_2_teacher_json \
  --output artifacts/judge_scores/json_checkpoint1_vs_checkpoint2.jsonl \
  --summary-output artifacts/summary/json_checkpoint1_vs_checkpoint2_summary.json
```

Build the final three-checkpoint summary:

```bash
python scripts/build_three_checkpoint_summary.py --config configs/experiment.yaml
python scripts/select_qualitative_examples.py --config configs/experiment.yaml
```

This writes:

- `artifacts/summary/three_checkpoint_summary.json`
- `artifacts/summary/three_checkpoint_summary.md`
- `artifacts/summary/qualitative_examples.json`
- `artifacts/summary/qualitative_examples.md`

## Smoke Test

Use this for a quick local check without training or API calls:

```bash
python scripts/build_json_instruct.py --config configs/smoke_test.yaml --use-reference-output
python scripts/validate_assignment3.py
```

Final submission verification:

```bash
PYTHONPATH=src python3 scripts/validate_assignment3.py
PYTHONPATH=src python3 scripts/verify_submission_artifacts.py
python3 -m compileall src/assignment3 scripts
```

## HPC Jobs

Example Slurm launch scripts are provided:

- `hpc/stage1_train.sbatch`
- `hpc/stage2_train.sbatch`
- `hpc/eval.sbatch`

Before running on UTSA HPC, update partition names, module commands, account settings, wall time, and virtualenv activation as needed.

## Ablations

The main configuration uses `yahma/alpaca-cleaned`, 150 Alpaca eval prompts, 100 held-out JSON eval prompts, QLoRA rank 16, `target_modules: all-linear`, cosine schedule with 3% warmup, Stage 1 for 3 epochs, and Stage 2 for 2 epochs at `2e-5`.

Ready-to-run Stage 2 ablation configs:

- `configs/ablations/stage2_lr_2e5.yaml`
- `configs/ablations/stage2_lr_1e5.yaml`
- `configs/ablations/stage2_lr_5e6.yaml`
- `configs/ablations/stage2_epochs_1.yaml`
- `configs/ablations/stage2_data_50pct.yaml`

## Assignment Coverage

- Student model: configured in `configs/experiment.yaml`.
- Alpaca Stage 1 data: prepared by `scripts/prepare_alpaca.py`.
- Teacher-generated JSON Stage 2 data: generated and validated by `scripts/build_json_instruct.py`.
- Required JSON task types: generated by `scripts/generate_json_seed_dataset.py`.
- QLoRA training: implemented in `src/assignment3/training/qlora.py`.
- Three-checkpoint inference: implemented in `scripts/run_inference.py`.
- Pairwise LLM judge with response-order randomization: implemented in `src/assignment3/evaluation/judge.py`.
- JSON qualitative judge evaluation: run through `scripts/run_judge_eval.py` on `json_predictions.jsonl`.
- Forgetting analysis: implemented in `scripts/build_three_checkpoint_summary.py`.
- Qualitative regression/stability/improvement examples: generated by `scripts/select_qualitative_examples.py`.
- Prompt templates: stored in `prompts/`.
- Final rubric checklist: `SUBMISSION_CHECKLIST.md`.
- Artifact integrity check: `scripts/verify_submission_artifacts.py`.
