#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
export PATH="$HOME/miniconda3/bin:$PATH"
export ALL_SEEDS="${ALL_SEEDS:-$HOME/Xuanyi_Li/energy80_rg_seed7_20261216}"
export PYBAMM_DISABLE_TELEMETRY=true PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export PYTHONPATH="$ALL_SEEDS/py25:$ALL_SEEDS/ref"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
test ! -e full && test ! -e progress && test ! -e batch || exit 2
python -u train90.py --check
mkdir batch full progress
date -Is
for s in 7 17 27 37 47; do
    echo "full $s"
    echo "progress $s"
done > batch/jobs
workers=$(python -c 'import os;print(min(4,len(os.sched_getaffinity(0))))')
echo "Workers=$workers"
run_one() {
    local arm=$1 s=$2
    echo "$(date -Is) starting $arm $s"
    if nice -n 5 python -u train90.py "$arm" "$s" > "$arm/seed_$s.log" 2>&1; then
        echo "$(date -Is) verified $arm $s"
        date -Is > "batch/ok_${arm}_$s"
    else
        echo "$(date -Is) failed $arm $s"
        date -Is > "batch/failed_${arm}_$s"
        return 1
    fi
}
export -f run_one
xargs -r -P "$workers" -n 2 bash -c 'run_one "$1" "$2"' _ < batch/jobs
date -Is > batch/all_verified
if test -f summarize90.py; then
    python -u summarize90.py
fi
date -Is
