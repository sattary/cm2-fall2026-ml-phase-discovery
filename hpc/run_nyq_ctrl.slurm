#!/bin/bash
#SBATCH --job-name=nyq_ctrl
#SBATCH --partition=bigmem
#SBATCH --nodelist=nod03
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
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
SC="$PROJ/code/run_nyquist_control.py"
OD="$PROJ/data"
mkdir -p "$PROJ/logs" "$OD"
cd "$PROJ"

"$PY" "$SC" --kind even_34 --seed 0 --out-dir "$OD" & p1=$!
"$PY" "$SC" --kind even_34 --seed 1 --out-dir "$OD" & p2=$!
"$PY" "$SC" --kind frozen16_32 --seed 0 --out-dir "$OD" & p3=$!
"$PY" "$SC" --kind frozen16_32 --seed 1 --out-dir "$OD" & p4=$!
wait "$p1" "$p2" "$p3" "$p4"
echo "nyq_ctrl completed successfully."
