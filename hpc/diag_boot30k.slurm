#!/bin/bash
#SBATCH --job-name=diag_boot30k
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=2G
#SBATCH --time=00:10:00
#SBATCH --array=0-15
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
mkdir -p "$PROJ/logs" "$PROJ/data/diag_boot"
cd "$PROJ"

TAGS=(
  b32_e0.10_b20 b32_e0.10_b40 b32_e0.10_b20_s0.40 b32_e0.10_b40_s0.40
  b32_e0.05_b20_s0.30 b32_e0.05_b40_s0.30 b32_e0.20_b20_s0.50 b32_e0.20_b40_s0.50
  n33_e0.10_b20_s0.40 n33_e0.10_b40_s0.40 qgt_e0.05_b20_s0.30 qgt_e0.10_b20_s0.40
  qgt_e0.20_b20_s0.50 hyb_e0.10_b20_s0.40 hyb_e0.05_b20_s0.30 rec_e0.10_b20_s0.40
)
ARMS=(
  baseline_32 baseline_32 baseline_32 baseline_32
  baseline_32 baseline_32 baseline_32 baseline_32
  nyquist_33  nyquist_33  qgt_33      qgt_33
  qgt_33      hybrid_33   hybrid_33   recon_33
)
EXTRAS=(
  "--eta 0.10 --boot-every 20"
  "--eta 0.10 --boot-every 40"
  "--eta 0.10 --boot-every 20 --trail-s 0.40"
  "--eta 0.10 --boot-every 40 --trail-s 0.40"
  "--eta 0.05 --boot-every 20 --trail-s 0.30"
  "--eta 0.05 --boot-every 40 --trail-s 0.30"
  "--eta 0.20 --boot-every 20 --trail-s 0.50"
  "--eta 0.20 --boot-every 40 --trail-s 0.50"
  "--eta 0.10 --boot-every 20 --trail-s 0.40"
  "--eta 0.10 --boot-every 40 --trail-s 0.40"
  "--eta 0.05 --boot-every 20 --trail-s 0.30"
  "--eta 0.10 --boot-every 20 --trail-s 0.40"
  "--eta 0.20 --boot-every 20 --trail-s 0.50"
  "--eta 0.10 --boot-every 20 --trail-s 0.40"
  "--eta 0.05 --boot-every 20 --trail-s 0.30"
  "--eta 0.10 --boot-every 20 --trail-s 0.40"
)

i="${SLURM_ARRAY_TASK_ID:?}"
od="$PROJ/data/diag_boot/${TAGS[$i]}"
mkdir -p "$od"
line=$("$PY" "$PROJ/code/run_chern50.py" --arm "${ARMS[$i]}" --seed 0 --budget 30000 \
  ${EXTRAS[$i]} --out-dir "$od" --force)
echo "CFG=${TAGS[$i]} | $line"
