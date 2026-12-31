#!/bin/bash
#SBATCH --job-name=bench_single_node
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=12G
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

# (a) Single-node scaling: 1, 4, 8, 16 concurrent workers, wall time each.
for n in 1 4 8 16; do
  echo "=== scaling check: $n concurrent worker(s) ==="
  mkdir -p "$PROJ/data/bench/n${n}"
  pids=()
  starts=()
  for ((s = 0; s < n; s++)); do
    starts+=("$(date +%s)")
    "$PY" "$PROJ/code/run_chern50.py" --arm baseline_32 --budget 10000 \
      --seed "$s" --out-dir "$PROJ/data/bench/n${n}" --force \
      >"$PROJ/logs/bench_n${n}_s${s}.out" 2>"$PROJ/logs/bench_n${n}_s${s}.err" &
    pids+=($!)
  done
  rc=0
  for ((i = 0; i < n; i++)); do
    if wait "${pids[$i]}"; then
      echo "n=$n seed=$i wall=$(( $(date +%s) - starts[$i] ))s"
    else
      echo "n=$n seed=$i FAILED" >&2
      rc=1
    fi
  done
  if [ "$rc" -ne 0 ]; then
    echo "ERROR: scaling check failed at n=$n" >&2
    exit 1
  fi
done

# (b) 30k sanity verification (baseline_32, random, qgt_tune in parallel!).
echo "=== 30k sanity + qgt_tune in parallel ==="
mkdir -p "$PROJ/data/bench/s30k"
"$PY" "$PROJ/code/run_chern50.py" --arm baseline_32 --budget 30000 \
  --seed 0 --out-dir "$PROJ/data/bench/s30k" --force & p1=$!
"$PY" "$PROJ/code/run_chern50.py" --arm random --budget 30000 \
  --seed 0 --out-dir "$PROJ/data/bench/s30k" --force & p2=$!
"$PY" "$PROJ/code/run_chern50.py" --arm qgt_tune --seed 999 \
  --budget 30000 --out-dir "$PROJ/data" --force & p3=$!
wait "$p1" "$p2" "$p3"

echo "bench_single_node completed successfully."
