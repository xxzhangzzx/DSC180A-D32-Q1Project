#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [ "$#" -lt 2 ]; then
  printf 'Usage: bash run.sh cifar|mnist STAGE [arguments]\n' >&2
  exit 2
fi
case "$1" in
  cifar) runner=cifar_runner.py ;;
  mnist) runner=mnist_runner.py ;;
  *) printf 'First argument must be cifar or mnist.\n' >&2; exit 2 ;;
esac
shift
task_cpu_threads="${CHECKPOINT_CPU_THREADS:-4}"
export OPENBLAS_NUM_THREADS="$task_cpu_threads"
export OMP_NUM_THREADS="$task_cpu_threads"
export MKL_NUM_THREADS="$task_cpu_threads"
export MPLBACKEND=Agg
export MPLCONFIGDIR="$(pwd)/runs/.matplotlib"
mkdir -p "$MPLCONFIGDIR"
exec python -u "$runner" "$@" --cpu-threads "$task_cpu_threads"
