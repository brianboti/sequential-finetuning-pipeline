#!/bin/bash
#SBATCH --job-name=assignment3-eval
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=artifacts/training_logs/eval_%j.out

set -euo pipefail

module purge
module load cuda

cd "${SLURM_SUBMIT_DIR}"
mkdir -p artifacts/training_logs artifacts/summary artifacts/judge_scores

python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
pip install -e .

python -V
nvidia-smi || true
python scripts/validate_assignment3.py

python scripts/run_inference.py --config configs/experiment.yaml --checkpoint baseline --eval-suite alpaca
python scripts/run_inference.py --config configs/experiment.yaml --checkpoint stage1 --eval-suite alpaca
python scripts/run_inference.py --config configs/experiment.yaml --checkpoint stage2 --eval-suite alpaca
python scripts/run_inference.py --config configs/experiment.yaml --checkpoint baseline --eval-suite json
python scripts/run_inference.py --config configs/experiment.yaml --checkpoint stage1 --eval-suite json
python scripts/run_inference.py --config configs/experiment.yaml --checkpoint stage2 --eval-suite json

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

python scripts/run_judge_eval.py \
  --config configs/experiment.yaml \
  --responses-a artifacts/baseline_outputs/alpaca_predictions.jsonl \
  --responses-b artifacts/checkpoint_2_outputs/alpaca_predictions.jsonl \
  --checkpoint-a checkpoint_0_base \
  --checkpoint-b checkpoint_2_teacher_json \
  --output artifacts/judge_scores/checkpoint0_vs_checkpoint2.jsonl \
  --summary-output artifacts/summary/checkpoint0_vs_checkpoint2_summary.json

python scripts/run_judge_eval.py \
  --config configs/experiment.yaml \
  --responses-a artifacts/baseline_outputs/json_predictions.jsonl \
  --responses-b artifacts/checkpoint_1_outputs/json_predictions.jsonl \
  --checkpoint-a checkpoint_0_base \
  --checkpoint-b checkpoint_1_alpaca \
  --output artifacts/judge_scores/json_checkpoint0_vs_checkpoint1.jsonl \
  --summary-output artifacts/summary/json_checkpoint0_vs_checkpoint1_summary.json

python scripts/run_judge_eval.py \
  --config configs/experiment.yaml \
  --responses-a artifacts/checkpoint_1_outputs/json_predictions.jsonl \
  --responses-b artifacts/checkpoint_2_outputs/json_predictions.jsonl \
  --checkpoint-a checkpoint_1_alpaca \
  --checkpoint-b checkpoint_2_teacher_json \
  --output artifacts/judge_scores/json_checkpoint1_vs_checkpoint2.jsonl \
  --summary-output artifacts/summary/json_checkpoint1_vs_checkpoint2_summary.json

python scripts/run_judge_eval.py \
  --config configs/experiment.yaml \
  --responses-a artifacts/baseline_outputs/json_predictions.jsonl \
  --responses-b artifacts/checkpoint_2_outputs/json_predictions.jsonl \
  --checkpoint-a checkpoint_0_base \
  --checkpoint-b checkpoint_2_teacher_json \
  --output artifacts/judge_scores/json_checkpoint0_vs_checkpoint2.jsonl \
  --summary-output artifacts/summary/json_checkpoint0_vs_checkpoint2_summary.json

python scripts/aggregate_results.py \
  --config configs/experiment.yaml \
  --alpaca-predictions artifacts/checkpoint_1_outputs/alpaca_predictions.jsonl \
  --json-predictions artifacts/checkpoint_1_outputs/json_predictions.jsonl \
  --judge-output artifacts/judge_scores/checkpoint0_vs_checkpoint1.jsonl \
  --output artifacts/summary/checkpoint1_summary.json

python scripts/aggregate_results.py \
  --config configs/experiment.yaml \
  --alpaca-predictions artifacts/checkpoint_2_outputs/alpaca_predictions.jsonl \
  --json-predictions artifacts/checkpoint_2_outputs/json_predictions.jsonl \
  --judge-output artifacts/judge_scores/checkpoint1_vs_checkpoint2.jsonl \
  --output artifacts/summary/checkpoint2_summary.json

python scripts/build_three_checkpoint_summary.py --config configs/experiment.yaml
python scripts/select_qualitative_examples.py --config configs/experiment.yaml
