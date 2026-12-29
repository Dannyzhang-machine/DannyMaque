#!/usr/bin/env bash
# 编译 libriichi 的 Python 模块（自对弈与评估用的对战模块 libriichi.arena）。在 training/selfplay 目录执行：
#   bash scripts/build_libriichi.sh
# 源码是仓库里的 training/libriichi（Mortal 上游提交 0cff2b52 + 补丁：分座位摸牌流、每座位指定引擎的 Table，
# 见 training/libriichi/PATCHES.md），与 mjvalue_rs 引用的是同一份，所以对战里的观测编码与训练数据完全一致。
# 产物：mjselfplay/libriichi.so（Linux）。Windows 本机的 software/mjai_bot/example/libriichi.pyd 是软件用的上游版本，
# 没有这两个补丁；本机要跑新评估时先在 Windows 上编译本目录（见 training/libriichi/PATCHES.md）。
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python3}
CARGO=${CARGO:-$(command -v cargo || echo "$HOME/.cargo/bin/cargo")}
[ -x "$CARGO" ] || { echo "没有找到 cargo"; exit 1; }
manifest=$(cd ../libriichi && pwd)/Cargo.toml
echo "libriichi 源码：$manifest"
export PYO3_PYTHON=$($PY -c "import sys; print(sys.executable)")
"$CARGO" build --release --lib --manifest-path "$manifest" --target-dir build/libriichi
cp build/libriichi/release/libriichi.so mjselfplay/libriichi.so
if grep -aq "mi_thread_init" mjselfplay/libriichi.so; then
    echo "libriichi.so 里仍有 mimalloc（应为系统分配器，见 training/libriichi/PATCHES.md 补丁 4）"; exit 1
fi
$PY -c "import sys; sys.path.insert(0, '.'); from mjselfplay import load_libriichi; l = load_libriichi(); print('libriichi 就绪', l.arena.OneVsThree, l.arena.Table)"
