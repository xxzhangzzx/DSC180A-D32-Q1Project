#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export MPLBACKEND=Agg
export MPLCONFIGDIR="$(pwd)/runs/.matplotlib"
mkdir -p "$MPLCONFIGDIR"
python -m pip install -r requirements.txt
python environment_check.py --output runs/environment.json
printf '\nEnvironment verified. Run the benchmark before starting full experiments.\n'

