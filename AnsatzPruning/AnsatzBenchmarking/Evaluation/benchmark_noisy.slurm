#!/bin/bash
# Noisy (FakeTorino) benchmark on PACE-ICE: job array, one task per (backend, method), 1 node x 10 CPUs.
#SBATCH --job-name=vqa_noisy
#SBATCH --account=coc
#SBATCH --qos=coe-ice
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10       # = number of problems (10)
#SBATCH --mem=32G
#SBATCH --time=18:00:00          # noisy runs are slow; must be <= MaxWall of coe-ice
#SBATCH --array=0-19             # backend = id/5 (combined,gate,readout,ideal); method = id%5
#SBATCH --output=logs/%x_%A_%a.out

set -euo pipefail

METHODS=(MomentumBuilder MomentumSA_Phased MomentumSA_Merged EfficientSU2 ADAPT-VQE)
BACKENDS=(combined gate readout ideal)
METHOD="${METHODS[$((SLURM_ARRAY_TASK_ID % 5))]}"
BACKEND="${BACKENDS[$((SLURM_ARRAY_TASK_ID / 5))]}"

module load python/3.11.9
source ~/venvs/qiskit/bin/activate

export PYTHONPATH="$HOME/QEVIP/VQA/AnsatzPruning:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

cd "$HOME/QEVIP/VQA/AnsatzPruning/AnsatzBenchmarking/Evaluation"
OUT=/storage/ice1/4/7/msalazar47/vqa_results/noisy

echo "Array task $SLURM_ARRAY_TASK_ID -> $BACKEND / $METHOD on $(hostname)"
# Adjust the script name if yours differs (I assumed NoisyBenchmark.py)
python NoisyBenchmark.py --method "$METHOD" --backends "$BACKEND" --trials 3 --workers 10 --outdir "$OUT"

# After ALL array tasks finish, merge once by hand:
#   python NoisyBenchmark.py --merge --outdir /storage/ice1/4/7/msalazar47/vqa_results/noisy
