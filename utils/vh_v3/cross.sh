#!/bin/bash
# 3090 双卡：生成模拟对局，再做四次对照。bash cross.sh 场数
cd "$(dirname "$0")"; P=python3; O=$PWD/runs/cross; mkdir -p $O; export PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
(cd ../rule_pool_20261224 && env CUDA_DEVICE_ORDER=PCI_BUS_ID RAYON_NUM_THREADS=6 MALLOC_ARENA_MAX=4 MJ_GRAPH_FIXED_BATCH=64 MJ_GRAPH_MAX_BATCH=256 MJ_INFERENCE_TRANSFER_DTYPE=bf16 \
 MJ_HAND_ANALYSIS_CACHE=65536 MJ_GPU_SP_LIBRARY=auto MJ_RESULT_DEVICE_LOCKS=1 MJ_OVERLAP_GRAPH_INPUT=1 MJ_SHANTEN_CACHE_ENTRIES=0 MJ_POLICY_FP32_GUARD_MARGIN=0 $P ../vh_v3_20261225/gen_sim.py $O $1) > $O/gen.log 2>&1 || exit 1
one() { CUDA_VISIBLE_DEVICES=$1 $P cross.py $2 $O $O/$2.json > $O/$2.log 2>&1; }
(one 0 none; one 0 human) & (one 1 pi0; one 1 pool) & wait
