#!/usr/bin/env bash
# Build the ron_points encoder in an isolated copy of utils/value.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python3}
test -f ../../external/libriichi/Cargo.toml || { echo "Run python scripts/setup_engine.py first" >&2; exit 1; }
if [[ ! -d value ]]; then
    mkdir value
    cp -r ../value/mjvalue ../value/scripts value/
    mkdir value/mjvalue_rs
    cp -r ../value/mjvalue_rs/{Cargo.toml,src} value/mjvalue_rs/
    "$PY" patch_rs.py value
    ln -s ../grp grp
fi
cd value
export PY
bash scripts/build_rust.sh
