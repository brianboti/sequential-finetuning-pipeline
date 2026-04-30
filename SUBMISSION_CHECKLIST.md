# Assignment 3 Submission Checklist

This checklist maps the repository contents directly to the grading rubric.

## Running System - 30%

- Two-stage QLoRA pipeline: `scripts/train_stage1.py`, `scripts/train_stage2.py`, `src/assignment3/training/qlora.py`.
- Alpaca data preparation: `scripts/prepare_alpaca.py`, `src/assignment3/data/alpaca.py`.
- Teacher-generated JSON data construction: `scripts/generate_json_seed_dataset.py`, `scripts/build_json_instruct.py`, `src/assignment3/data/json_instruct.py`.
- Three-checkpoint inference: `scripts/run_inference.py`.
- Automatic metrics: `scripts/aggregate_results.py`, `src/assignment3/evaluation/aggregate.py`, `src/assignment3/evaluation/json_metrics.py`.
- Pairwise judge evaluation: `scripts/run_judge_eval.py`, `src/assignment3/evaluation/judge.py`.
- Final summaries: `artifacts/summary/three_checkpoint_summary.md`, `artifacts/summary/checkpoint_comparison_table.csv`.

## UTSA HPC Training Pipeline - 15%

- Stage 1 Slurm script: `hpc/stage1_train.sbatch`.
- Stage 2 Slurm script: `hpc/stage2_train.sbatch`.
- Evaluation Slurm script: `hpc/eval.sbatch`.
- Stage 1 training log: `artifacts/training_logs/stage1_train.log`.
- Stage 2 training log: `artifacts/training_logs/stage2_train.log`.
- Slurm stdout/stderr logs: `artifacts/training_logs/slurm_stage1.out`, `artifacts/training_logs/slurm_stage2.out`.
- Loss curves: `artifacts/summary/loss_curves.png`.

## Write-Up Blog Post - 40%

- Final report: `REPORT.md`.
- Methodology: model choice, data, imitation learning, training design, teacher/judge setup.
- Experiments: three-checkpoint table, Alpaca evaluation, JSON evaluation, ablation table.
- Analysis: forgetting analysis, per-category discussion, error taxonomy, qualitative examples.
- Figures: loss curves and forgetting curve.
- Reproduction instructions: `README.md`.

## Prompt Engineering - 15%

- Teacher prompt: `prompts/teacher_json_generation.jinja2`.
- Judge prompt: `prompts/judge_pairwise.jinja2`.
- Student inference prompt: `prompts/student_inference.jinja2`.
- SFT training prompt: `prompts/sft_training_example.jinja2`.
- Student formatting system prompt: `prompts/student_formatting_system.txt`.
- Full prompt appendix: `REPORT.md`.

## Final Validation Commands

```bash
PYTHONPATH=src python3 scripts/validate_assignment3.py
PYTHONPATH=src python3 scripts/verify_submission_artifacts.py
python3 -m compileall src/assignment3 scripts
```
