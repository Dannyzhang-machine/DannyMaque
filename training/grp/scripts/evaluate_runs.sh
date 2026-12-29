#!/usr/bin/env bash
# 评估全部训练结果，并汇总、导出、打包。train_server.sh 最后会自动调用；也可以单独运行：
#   bash scripts/evaluate_runs.sh
# 对 runs/ 下每个有 best.pt 的训练：
#   1. 若还没校准，在 valid_calib 上拟合温度并写回 best.pt
#   2. 在 valid_select 上评估，写 eval_valid_select.json（含分层指标、可靠性曲线、边界局面）
# 然后：
#   3. 生成 runs/summary.md 对比表，按 valid_select 的 perm_nll 选出最佳训练
#   4. 导出最佳模型：完整项目里导出到仓库的 models/grp/，只上传了 training/grp 时导出到 export/
#   5. 打包 grp_results_<时间>.tgz（评估报告、日志、各训练的 best.pt、导出模型）
# test 划分不在这里评估：设计冻结后再用 python -m mjgrp.evaluate --split test --allow-test。
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1
DATA=${DATA:-data/grp_v1.npz}
PY=${PY:-python3}
NAME=${NAME:-grp_v2}  # 第一版 grp_v1_20261013 已定版，新训练默认导出为 grp_v2

shopt -s nullglob
runs=(runs/*/best.pt)
[ ${#runs[@]} -gt 0 ] || { echo "runs/ 下没有 best.pt"; exit 1; }
for ckpt in "${runs[@]}"; do
    dir=$(dirname "$ckpt")
    case "$(basename "$dir")" in _*) continue ;; esac
    if [ -f "$dir/eval_valid_select.json" ] && [ "$dir/eval_valid_select.json" -nt "$ckpt" ]; then
        echo "跳过 $dir（已评估）"
        continue
    fi
    echo "== 评估 $dir"
    $PY -m mjgrp.evaluate --ckpt "$ckpt" --data "$DATA" --fit-temperature --split valid_select
done

$PY -m mjgrp.report --runs runs --out runs/summary.md --best-file runs/BEST
best=$(cat runs/BEST)
if [ -d ../../models ]; then EXPORT_DIR=../../models/grp; else EXPORT_DIR=export; fi
mkdir -p "$EXPORT_DIR"
echo "== 导出最佳模型 runs/$best → $EXPORT_DIR/$NAME.pt"
$PY -m mjgrp.export --run "runs/$best" --name "$NAME" --out-dir "$EXPORT_DIR"
cp "$EXPORT_DIR/$NAME.pt" "$EXPORT_DIR/$NAME.json" runs/

pkg="grp_results_$(date +%Y%m%d_%H%M).tgz"
tar czf "$pkg" runs/summary.md runs/BEST runs/*.log runs/*/best.pt runs/*/*.json runs/*/metrics.jsonl \
    "runs/$NAME.pt" "runs/$NAME.json"
echo "打包完成：training/grp/$pkg"
echo "提交方式二选一："
echo "  a) 在完整项目里且有写权限：cd ../.. && git add models/grp && git commit -m 'Add trained GRP $NAME' && git push"
echo "  b) 把 $pkg 发回给仓库主人"
