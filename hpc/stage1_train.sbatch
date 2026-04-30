#!/bin/bash
#SBATCH --job-name=assignment3-stage1
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --output=artifacts/training_logs/stage1_%j.out

set -euo pipefail

module purge
module load cuda

cd "${SLURM_SUBMIT_DIR}"
mkdir -p artifacts/training_logs artifacts/summary

python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
pip install -e .

python -V
nvidia-smi || true
python scripts/validate_assignment3.py
python scripts/prepare_alpaca.py --config configs/experiment.yaml
python scripts/train_stage1.py --config configs/experiment.yaml
