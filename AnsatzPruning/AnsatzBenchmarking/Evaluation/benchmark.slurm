#!/bin/bash
# Noiseless benchmark on PACE-ICE: job array, one task per method, 1 node x 10 CPUs each.
#SBATCH --job-name=vqa_noiseless
#SBATCH --account=coc
#SBATCH --qos=coe-ice
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10       # = number of problems (10)
#SBATCH --mem=32G
#SBATCH --time=18:00:00          # must be <= MaxWall of coe-ice; raise/lower after a timing test
#SBATCH --array=0-4              # 0 MomentumBuilder | 1 MomentumSA_Phased | 2 MomentumSA_Merged | 3 EfficientSU2 | 4 ADAPT-VQE
#SBATCH --output=logs/%x_%A_%a.out

set -euo pipefail

METHODS=(MomentumBuilder MomentumSA_Phased MomentumSA_Merged EfficientSU2 ADAPT-VQE)
METHOD="${METHODS[$SLURM_ARRAY_TASK_ID]}"

module load python/3.11.9
source ~/venvs/qiskit/bin/activate

export PYTHONPATH="$HOME/AnsatzPruning:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

cd "$HOME/AnsatzPruning/AnsatzBenchmarking/Evaluation"
OUT=/storage/ice1/4/7/msalazar47/vqa_results/noiseless

echo "Array task $SLURM_ARRAY_TASK_ID -> $METHOD on $(hostname)"
python NoiselessBenchmark.py --method "$METHOD" --trials 3 --workers 10 --outdir "$OUT"

# After ALL array tasks finish, merge once by hand:
#   python NoiselessBenchmark.py --merge --outdir /storage/ice1/4/7/msalazar47/vqa_results/noiseless
