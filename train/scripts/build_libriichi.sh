#!/usr/bin/env bash
# Build the patched libriichi Python extension module (providing libriichi.arena).
# Prerequisite: run `python scripts/setup_engine.py` from the repository root so that
# external/libriichi (pinned Mortal upstream + patches in patches/) is prepared.
# Usage (from train/):
#   bash scripts/build_libriichi.sh
# Override engine directory via LIBRIICHI_DIR if desired.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python3}
CARGO=${CARGO:-$(command -v cargo || echo "$HOME/.cargo/bin/cargo")}
[ -x "$CARGO" ] || { echo "cargo not found; install Rust >= 1.85 first"; exit 1; }

REPO_ROOT=$(cd .. && pwd)
LIBRIICHI_DIR=${LIBRIICHI_DIR:-"$REPO_ROOT/external/libriichi"}
manifest="$LIBRIICHI_DIR/Cargo.toml"
if [ ! -f "$manifest" ]; then
    echo "Missing $manifest. Run 'python scripts/setup_engine.py' from the repository root first." >&2
    exit 1
fi
echo "libriichi source: $manifest"
export PYO3_PYTHON=$($PY -c "import sys; print(sys.executable)")
"$CARGO" build --release --lib --manifest-path "$manifest" --target-dir build/libriichi
cp build/libriichi/release/libriichi.so mjselfplay/libriichi.so
if grep -aq "mi_thread_init" mjselfplay/libriichi.so; then
    echo "libriichi.so still links mimalloc (expected system allocator; see patches/README.md)"; exit 1
fi
$PY -c "import sys; sys.path.insert(0, '.'); from mjselfplay import load_libriichi; l = load_libriichi(); print('libriichi ready:', l.arena.OneVsThree, l.arena.Table)"
