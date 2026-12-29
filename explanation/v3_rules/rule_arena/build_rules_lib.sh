#!/usr/bin/env bash
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../../.." && pwd)
src="$HERE/_build/libriichi"
export CARGO_TARGET_DIR="$HERE/_build/target"
PY=${PY:-python3}
CARGO=${CARGO:-$(command -v cargo || echo "$HOME/.cargo/bin/cargo")}
export PYO3_PYTHON=$("$PY" -c 'import sys; print(sys.executable)')
mkdir -p "$src" "$HERE/lib"
rsync -a --checksum --delete --exclude=/target/ "$ROOT/training/libriichi/" "$src/"
cd "$src"
patch --batch --forward --fuzz=0 -p1 < "$HERE/libriichi_rules.patch"
"$CARGO" build --release --lib --manifest-path "$src/Cargo.toml" --target-dir "$CARGO_TARGET_DIR"
artifact="$CARGO_TARGET_DIR/release/libriichi.so"
if grep -aq 'mi_thread_init' "$artifact"; then
    echo "Unexpected mimalloc in $artifact" >&2
    exit 1
fi
tmp=$(mktemp -d "$HERE/lib/.install.XXXXXX")
trap 'rm -f "$tmp/libriichi.so"; rmdir "$tmp"' EXIT
cp "$artifact" "$tmp/libriichi.so"
"$PY" -B - "$tmp/libriichi.so" <<'PY'
import importlib.util
import sys

spec = importlib.util.spec_from_file_location("libriichi", sys.argv[1])
lib = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = lib
spec.loader.exec_module(lib)
table = lib.arena.Table
table()
for rule in ("standard", "shared", "double"):
    for length in (4, 8):
        table(ron_rule=rule, game_length=length)
for invalid in ({"ron_rule": "unknown"}, {"game_length": 5}):
    try:
        table(**invalid)
    except ValueError:
        continue
    raise RuntimeError(f"Accepted invalid rule: {invalid}")
PY
mv -f "$tmp/libriichi.so" "$HERE/lib/libriichi.so"
echo "$HERE/lib/libriichi.so"
