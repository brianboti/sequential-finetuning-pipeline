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

python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
pip install -e .

python scripts/run_inference.py --config configs/experiment.yaml --checkpoint baseline --eval-suite alpaca
python scripts/run_inference.py --config configs/experiment.yaml --checkpoint stage1 --eval-suite alpaca
python scripts/run_inference.py --config configs/experiment.yaml --checkpoint stage2 --eval-suite alpaca
python scripts/run_inference.py --config configs/experiment.yaml --checkpoint baseline --eval-suite json
python scripts/run_inference.py --config configs/experiment.yaml --checkpoint stage1 --eval-suite json
python scripts/run_inference.py --config configs/experiment.yaml --checkpoint stage2 --eval-suite json
