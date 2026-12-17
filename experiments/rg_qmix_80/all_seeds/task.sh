#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export PYBAMM_DISABLE_TELEMETRY=true PYTHONPATH=$PWD/py25:$PWD/ref
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
date
python -u run80.py "$@"
python -u report80.py "$1" --baseline mba80
python -u audit80.py "$1" --workers 1
date
echo VERIFIED
