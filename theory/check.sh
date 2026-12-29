#!/bin/bash
# 核对全部证明。需要 Lean 4.19.0 和已编译的 Mathlib v4.19.0，位置可用环境变量改。
set -eu
if [ -n "${LEAN_BIN:-}" ]; then export PATH="$LEAN_BIN:$PATH"; fi
ML=${MATHLIB:?Set MATHLIB to a built mathlib4 checkout}
D=$(cd "$(dirname "$0")" && { pwd -W 2>/dev/null || pwd; }); cd "$ML" || exit 1; p=()
for f in Idle Curve Scale Reach Price Signal Branching Slack; do lake env lean "$D/$f.lean" & p+=($!); done
bad=0; for i in "${p[@]}"; do wait $i || bad=1; done; [ $bad = 0 ] && echo 全部通过 || { echo 有错误; exit 1; }
