#!/bin/bash
#SBATCH --job-name=run_chern50_array
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=2G
#SBATCH --time=02:00:00
#SBATCH --array=0-29
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err

set -euo pipefail
export HOME=/shared/home/sattary
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

PROJ=/shared/home/sattary/projects/ml_phase_discovery
PY="$PROJ/.venv/bin/python"
mkdir -p "$PROJ/logs" "$PROJ/data"
cd "$PROJ"

# Task map: 0-4 random, 5-9 baseline_32, 10-14 nyquist_33, 15-19 qgt_33,
# 20-24 hybrid_33, 25-29 recon_33; seeds 0-4 within each block.
task="${SLURM_ARRAY_TASK_ID:?SLURM_ARRAY_TASK_ID is not set}"
SEED=$(( task % 5 ))
if (( task < 5 )); then
  ARM=random
elif (( task < 10 )); then
  ARM=baseline_32
elif (( task < 15 )); then
  ARM=nyquist_33
elif (( task < 20 )); then
  ARM=qgt_33
elif (( task < 25 )); then
  ARM=hybrid_33
else
  ARM=recon_33
fi

EXTRA=(--eta "${ETA_ALL:-0.10}" --trail-s "${TRAIL_S:-0.083}" --boot-every "${BOOT_EVERY:-40}")
if [ "$ARM" = "qgt_33" ]; then
  EXTRA=(--eta "${QGT_ETA:-0.20}" --trail-s "${TRAIL_S:-0.083}" --boot-every "${BOOT_EVERY:-40}")
elif [ "$ARM" = "random" ]; then
  EXTRA=()
fi

echo "task=$task arm=$ARM seed=$SEED budget=${BUDGET:-300000} extra=${EXTRA[*]}"
"$PY" "$PROJ/code/run_chern50.py" --arm "$ARM" --seed "$SEED" \
  --budget "${BUDGET:-300000}" --out-dir "$PROJ/data" "${EXTRA[@]}"
