#!/usr/bin/env bash
# Waits until every planned F1/F2 block exists, then runs the analysis once.
HERE=$(cd "$(dirname "$0")" && pwd); cd "$HERE"
PY=${PY:-python3}
while true; do
    left=$("$PY" -B -c "from layout import f1_jobs,f2_jobs,part; print(sum(not part(j).is_file() for j in f1_jobs()+f2_jobs()))")
    echo "$(date '+%F %T') blocks left: $left"
    [[ "$left" == "0" ]] && break
    sleep 300
done
"$PY" -B analyze_final.py > results/logs/analysis.log 2>&1 && echo "$(date '+%F %T') analysis done" || echo "$(date '+%F %T') analysis FAILED, see results/logs/analysis.log"
