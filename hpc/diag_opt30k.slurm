#!/bin/bash
#SBATCH --job-name=diag_opt30k
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=12G
#SBATCH --time=00:10:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail
export HOME=/shared/home/sattary
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

PROJ=/shared/home/sattary/projects/ml_phase_discovery
PY="$PROJ/.venv/bin/python"
mkdir -p "$PROJ/logs" "$PROJ/data/diag_opt"
cd "$PROJ"

run_cfg() {
  local tag="$1" arm="$2" opt="$3" eta="$4" extra="$5"
  local od="$PROJ/data/diag_opt/$tag"
  mkdir -p "$od"
  local line
  line=$("$PY" "$PROJ/code/run_chern50.py" --arm "$arm" --seed 0 --budget 30000 \
    --opt "$opt" --eta "$eta" $extra --out-dir "$od" --force)
  echo "CFG=$tag | $line"
}

pids=()
run_cfg adam_proj_0.005 baseline_32 adam 0.005 "" & pids+=($!)
run_cfg adam_proj_0.015 baseline_32 adam 0.015 "" & pids+=($!)
run_cfg adam_proj_0.04  baseline_32 adam 0.04  "" & pids+=($!)
run_cfg adam_proj_0.10  baseline_32 adam 0.10  "" & pids+=($!)
run_cfg adam_free_0.05  baseline_32 adam 0.05  "--no-project" & pids+=($!)
run_cfg adam_free_0.20  baseline_32 adam 0.20  "--no-project" & pids+=($!)
run_cfg adam_free_1.24  baseline_32 adam 1.24  "--no-project" & pids+=($!)
run_cfg sgd_proj_0.20   baseline_32 sgd  0.20  "" & pids+=($!)
run_cfg sgd_proj_0.60   baseline_32 sgd  0.60  "" & pids+=($!)
run_cfg sgd_proj_1.24   baseline_32 sgd  1.24  "" & pids+=($!)
run_cfg sgd_proj_3.00   baseline_32 sgd  3.00  "" & pids+=($!)
run_cfg norm_proj_0.02  baseline_32 normgrad 0.02 "" & pids+=($!)
run_cfg norm_proj_0.05  baseline_32 normgrad 0.05 "" & pids+=($!)
run_cfg qgt_adam_0.015  qgt_33      adam 0.015 "" & pids+=($!)
run_cfg qgt_adam_0.04   qgt_33      adam 0.04  "" & pids+=($!)
run_cfg qgt_sgd_1.24    qgt_33      sgd  1.24  "" & pids+=($!)

for p in "${pids[@]}"; do wait "$p"; done
echo "diag_opt30k completed."
