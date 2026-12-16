#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYBAMM_DISABLE_TELEMETRY=true PYTHONPATH=$PWD/py25:$PWD/ref
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
s=$1
date
python -u multi_seed80.py "$s"
python -u audit80.py "multi/rg$s" --workers 1
echo "REPLAY_OK $s"
date
if [ -s "multi/mba$s/READY" ]; then
  python report80.py "multi/rg$s" --baseline "multi/mba$s"
else
  python report80.py "multi/rg$s"
fi
echo "VERIFIED $s"
date
