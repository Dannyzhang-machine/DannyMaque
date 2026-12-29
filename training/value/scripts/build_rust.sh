#!/usr/bin/env bash
# 构建 Rust 扩展 mjvalue_rs，并放到 mjvalue/ 包里（Linux 服务器）。在 training/value 目录执行：
#   bash scripts/build_rust.sh
# 需要 Rust ≥ 1.85（edition 2024）。没有时按提示安装（只装到当前用户的 ~/.cargo，不动系统 Python/CUDA）。
# 首次构建会从 crates.io 与 GitHub（Mortal 的 libriichi，固定提交）下载依赖，约 3–6 分钟。
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python3}
export PATH="$HOME/.cargo/bin:$PATH"
if ! command -v cargo >/dev/null 2>&1; then
    cat <<'MSG'
没有找到 cargo。安装 Rust（只装到当前用户目录）：
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
国内网络慢时先设镜像再安装：
  export RUSTUP_DIST_SERVER=https://rsproxy.cn RUSTUP_UPDATE_ROOT=https://rsproxy.cn/rustup
  curl --proto '=https' --tlsv1.2 -sSf https://rsproxy.cn/rustup-init.sh | sh -s -- -y --profile minimal
  并在 ~/.cargo/config.toml 写入 crates.io 镜像（见 README“常见问题”）
装好后执行 source ~/.cargo/env，再重新运行本脚本。
MSG
    exit 1
fi
ver=$(rustc --version | awk '{print $2}')
if [ "$(printf '%s\n1.85.0\n' "$ver" | sort -V | head -1)" != "1.85.0" ]; then
    echo "rustc $ver 太旧（需要 ≥ 1.85），运行 rustup update stable"
    exit 1
fi
echo "rustc $ver，Python $($PY -c 'import sys; print(sys.version.split()[0])')"
export PYO3_PYTHON="$(command -v "$PY")"
(cd mjvalue_rs && cargo build --release)
cp mjvalue_rs/target/release/libmjvalue_rs.so mjvalue/mjvalue_rs.so
if grep -aq "mi_thread_init" mjvalue/mjvalue_rs.so; then
    echo "mjvalue_rs.so 里仍有 mimalloc（应为系统分配器，见 training/libriichi/PATCHES.md 补丁 4）"; exit 1
fi
$PY -c "import sys; sys.path.insert(0, '.'); from mjvalue import load_ext; e = load_ext(); print('mjvalue_rs 就绪：obs', e.OBS_SHAPE, '动作', e.ACTION_SPACE)"
