#!/bin/bash
#SBATCH --job-name=run_fhs_ref
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:30:00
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
mkdir -p "$PROJ/logs" "$PROJ/data"
cd "$PROJ"

# ref1m and fhs_conv reference checks (arms of run_chern50.py), run concurrently.
echo "=== launching ref1m and fhs_conv concurrently ==="
"$PY" "$PROJ/code/run_chern50.py" --arm ref1m --out-dir "$PROJ/data" &
pid_ref=$!
"$PY" "$PROJ/code/run_chern50.py" --arm fhs_conv --out-dir "$PROJ/data" &
pid_conv=$!

rc=0
wait "$pid_ref" || rc=1
wait "$pid_conv" || rc=1
if [ "$rc" -ne 0 ]; then
  echo "ERROR: ref1m and/or fhs_conv failed" >&2
  exit 1
fi
echo "ref1m and fhs_conv completed successfully."
