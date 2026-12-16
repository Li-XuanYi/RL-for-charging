#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH=$PWD/py25:$PWD/ref PYBAMM_DISABLE_TELEMETRY=true
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
for s in 17 27 37 47; do
    until grep -q "^VERIFIED $s" multi/rg$s.log; do
        if ! kill -0 "$(cat multi/rg$s.pid)" 2>/dev/null; then
            grep -q "^VERIFIED $s" multi/rg$s.log || { echo "Check log for seed $s"; exit 1; }
        fi
        sleep 15
    done
    test -s "multi/mba$s/READY"
done
python -u aggregate80.py
tar -czf multi/rg80_four_results.tar.gz multi/summary multi/rg{17,27,37,47}{,.json,.log} multi/mba{17,27,37,47} multi/mba.log aggregate80.py multi_{worker,launch,finalize,mba}80.sh multi_seed80.py rescore_four.py
sha256sum multi/rg80_four_results.tar.gz > multi/rg80_four_results.sha256
date
echo SUMMARY_READY
