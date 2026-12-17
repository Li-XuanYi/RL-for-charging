#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export PYTHONPATH=$PWD/py25:$PWD/ref PYBAMM_DISABLE_TELEMETRY=true
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
for s in 17 27 37 47; do
  if [ -s multi/mba$s/READY ]; then continue; fi
  date
  if python -u rescore_four.py --seed "$s"; then
    date > "multi/mba$s/READY"
  else
    echo "failed to rescore seed $s"
  fi
done
date
