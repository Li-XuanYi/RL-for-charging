#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p multi
seeds=(17 27 37 47)
cores=(2 4 6 8)
for i in 0 1 2 3; do
    s=${seeds[$i]}
    test ! -e "multi/rg$s" && test ! -e "multi/rg$s.log" || { echo "Existing run: $s"; exit 1; }
    taskset -c "${cores[$i]}" true
done
for i in 0 1 2 3; do
    s=${seeds[$i]}
    nohup nice -n 5 taskset -c "${cores[$i]}" bash multi_worker80.sh "$s" </dev/null > "multi/rg$s.log" 2>&1 &
    echo $! > "multi/rg$s.pid"
    echo "seed=$s pid=$! cpu=${cores[$i]}"
done
sleep 8
date
tail -n 3 multi/rg*.log
