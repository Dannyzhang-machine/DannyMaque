#!/bin/bash
# bash sig_run.sh FOCAL LO HI OUT   4080 服务器双卡，可中断重跑
cd "$(dirname "$0")"; export SPB_FOCAL=$1 SPB_DEPTH=2; unset MJ_GPU_SP_LIBRARY; mkdir -p "$4"
~/.conda/envs/mypython/bin/python -u sig_run.py run $2 $3 0,1 "$4" --walls 4 --pre 48 --keep 8 --k 32 --origin 780000000 >> "$4/run.log" 2>&1; rc=$?
[ $rc = 0 ] && echo "$(date) blocks [$2,$3)" >> "$4/DONE" || echo "$(date) exit $rc" >> "$4/FAILED"
