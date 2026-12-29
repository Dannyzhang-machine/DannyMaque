#!/usr/bin/env bash
# Build the Rust extension mjvalue_rs and place it in mjvalue/ (Linux).
# Prerequisite: run `python scripts/setup_engine.py` from the repository root so that
# external/libriichi is prepared, and install Rust >= 1.85 (edition 2024).
# Usage (from utils/value):
#   bash scripts/build_rust.sh
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python3}
export PATH="$HOME/.cargo/bin:$PATH"
if ! command -v cargo >/dev/null 2>&1; then
    echo "cargo not found; install Rust >= 1.85 via https://rustup.rs first." >&2
    exit 1
fi
ver=$(rustc --version | awk '{print $2}')
if [ "$(printf '%s\n1.85.0\n' "$ver" | sort -V | head -1)" != "1.85.0" ]; then
    echo "rustc $ver is too old (requires >= 1.85); run 'rustup update stable'" >&2
    exit 1
fi
REPO_ROOT=$(cd ../.. && pwd)
if [ ! -f "$REPO_ROOT/external/libriichi/Cargo.toml" ]; then
    echo "Missing $REPO_ROOT/external/libriichi/Cargo.toml. Run 'python scripts/setup_engine.py' from the repository root first." >&2
    exit 1
fi
echo "rustc $ver, Python $($PY -c 'import sys; print(sys.version.split()[0])')"
export PYO3_PYTHON="$(command -v "$PY")"
(cd mjvalue_rs && cargo build --release)
cp mjvalue_rs/target/release/libmjvalue_rs.so mjvalue/mjvalue_rs.so
if grep -aq "mi_thread_init" mjvalue/mjvalue_rs.so; then
    echo "mjvalue_rs.so still links mimalloc (expected system allocator; see patches/README.md)" >&2
    exit 1
fi
$PY -c "import sys; sys.path.insert(0, '.'); from mjvalue import load_ext; e = load_ext(); print('mjvalue_rs ready: obs', e.OBS_SHAPE, 'actions', e.ACTION_SPACE)"
