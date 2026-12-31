#!/bin/bash
#SBATCH --job-name=run_suite1
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:25:00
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

echo "=== Running Suite 1 (1a, 1b, 1c) concurrently on IASBS HPC ==="
"$PY" "$PROJ/code/run_local.py" --only 1a --out-dir "$PROJ/data" --force & p1=$!
"$PY" "$PROJ/code/run_local.py" --only 1b --out-dir "$PROJ/data" --force & p2=$!
"$PY" "$PROJ/code/run_local.py" --only 1c --out-dir "$PROJ/data" --force & p3=$!
wait "$p1" "$p2" "$p3"
echo "Suite 1 completed successfully."
