#!/usr/bin/env bash
# GRP 服务器训练全流程。在 training/grp 目录执行；推荐用 nohup 后台方式启动：
#   bash scripts/start_nohup.sh            # 后台运行，断开 SSH 不受影响，日志在 runs/train_server.log
#   bash scripts/train_server.sh           # 前台运行（调试用）
# 默认单卡训练：GRP 只有 0.6M 参数、每步计算很小，多卡数据并行的通信开销反而拖慢速度。
# 批量/学习率/精度由 mjgrp/autotune.py 按硬件自动决定。确实需要时可用 NPROC=2 打开多卡数据并行。
# 步骤：环境与数据检查 → 自动配置预览 → 单元测试 → 小样本跑通测试 → 主线训练
#       → 对照训练（有两张卡时两个对照各占一张并行）→ 评估、汇总、导出、打包（scripts/evaluate_runs.sh）
# 任一步失败立即退出。重复执行会从各自的 last.pt 续训，已完成的训练不会重来。
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1   # nohup 下日志实时写出

DATA=${DATA:-data/grp_v1.npz}
NGPU=$(n=$(nvidia-smi -L 2>/dev/null | grep -c "^GPU"); echo $(( n > 0 ? n : 1 )))
NPROC=${NPROC:-1}           # 主线训练用几张卡（默认 1）
PY=${PY:-python3}
mkdir -p runs
stamp() { echo "[$(date '+%F %T')] $*"; }

stamp "== 1. 环境与数据检查"
$PY - <<'EOF'
import torch
print("torch", torch.__version__, "cuda", torch.version.cuda, "GPU 数", torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
    print(" ", i, torch.cuda.get_device_name(i), "bf16", torch.cuda.is_bf16_supported())
assert torch.cuda.is_available(), "没有可用 GPU"
EOF
test -f "$DATA" || { echo "缺少 $DATA：确认项目完整上传（training/grp/data/ 下应有 grp_v1.npz 与 grp_v1.manifest.json）"; exit 1; }
$PY - "$DATA" <<'EOF'
import hashlib, json, sys
from pathlib import Path
p = Path(sys.argv[1]); m = json.loads(p.with_suffix(".manifest.json").read_text(encoding="utf-8"))
sha = hashlib.sha256(p.read_bytes()).hexdigest()
assert sha == m["output_sha256"], f"数据文件 SHA256 不一致（上传不完整？）：{sha}"
print("数据校验通过：", m["games_kept"], "场，", m["boundaries"], "个边界")
EOF

stamp "== 2. 自动配置预览（主线 $NPROC 卡，本机共 $NGPU 张 GPU）"
NPROC=$NPROC $PY -m mjgrp.autotune

stamp "== 3. 单元测试"
$PY -m unittest discover -s tests

stamp "== 4. 小样本跑通测试（40 步）"
$PY -m mjgrp.train --config configs/grp_transformer.json --data "$DATA" --out-dir runs/_check_single \
    --set train.epochs=1 train.batch_games=256 train.log_every=20 --max-steps 40 --limit-train-games 20000
if [ "$NPROC" -gt 1 ]; then
    torchrun --standalone --nproc_per_node="$NPROC" -m mjgrp.train --config configs/grp_transformer.json --data "$DATA" \
        --out-dir runs/_check_ddp --set train.epochs=1 train.batch_games=256 train.log_every=20 --max-steps 40 --limit-train-games 20000
fi
rm -rf runs/_check_single runs/_check_ddp

stamp "== 5. 主线训练（$NPROC 卡，日志另存 runs/grp_transformer.log）"
if [ "$NPROC" -gt 1 ]; then
    torchrun --standalone --nproc_per_node="$NPROC" -m mjgrp.train --config configs/grp_transformer.json --data "$DATA" \
        --out-dir runs/grp_transformer --resume 2>&1 | tee -a runs/grp_transformer.log
else
    $PY -m mjgrp.train --config configs/grp_transformer.json --data "$DATA" \
        --out-dir runs/grp_transformer --resume 2>&1 | tee -a runs/grp_transformer.log
fi

stamp "== 6. 对照训练：MLP（无历史）与加宽 Transformer"
if [ "$NGPU" -gt 1 ]; then
    CUDA_VISIBLE_DEVICES=0 $PY -m mjgrp.train --config configs/grp_mlp.json --data "$DATA" --out-dir runs/grp_mlp --resume \
        >> runs/grp_mlp.log 2>&1 &
    PID_A=$!
    CUDA_VISIBLE_DEVICES=1 $PY -m mjgrp.train --config configs/grp_transformer_wide.json --data "$DATA" \
        --out-dir runs/grp_transformer_wide --resume >> runs/grp_transformer_wide.log 2>&1 &
    PID_B=$!
    wait $PID_A || { echo "MLP 对照失败，见 runs/grp_mlp.log"; exit 1; }
    wait $PID_B || { echo "加宽对照失败，见 runs/grp_transformer_wide.log"; exit 1; }
else
    $PY -m mjgrp.train --config configs/grp_mlp.json --data "$DATA" --out-dir runs/grp_mlp --resume >> runs/grp_mlp.log 2>&1
    $PY -m mjgrp.train --config configs/grp_transformer_wide.json --data "$DATA" --out-dir runs/grp_transformer_wide \
        --resume >> runs/grp_transformer_wide.log 2>&1
fi

stamp "== 7. 评估、汇总、导出与打包"
DATA="$DATA" PY="$PY" bash scripts/evaluate_runs.sh
stamp "全部完成"
