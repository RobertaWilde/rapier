#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

export CARGO_HOME="${CARGO_HOME:-/home/dev/.cargo}"
export RUSTUP_HOME="${RUSTUP_HOME:-/home/dev/.rustup}"
TOOLCHAIN_BIN="/home/dev/.rustup/toolchains/1.97.1-x86_64-unknown-linux-gnu/bin"
if [[ -x "${TOOLCHAIN_BIN}/cargo" ]]; then
  export PATH="${TOOLCHAIN_BIN}:${PATH}"
fi
export CARGO_NET_OFFLINE=true

cd "${ROOT}"

rustfmt --edition 2024 --check \
  src/network_rollback.rs \
  crates/rapier3d/tests/network_prediction_rollback.rs

cargo test -p rapier3d --lib network_rollback -- --test-threads=1

NETWORK_ROLLBACK_REPORT=1 \
NETWORK_ROLLBACK_STRICT_TIMING=1 \
  cargo test -p rapier3d --test network_prediction_rollback -- --test-threads=1

cargo test -p rapier3d --features serde-serialize \
  --test network_prediction_rollback -- --test-threads=1

cargo clippy -p rapier3d --lib -- -D warnings
cargo clippy -p rapier3d --test network_prediction_rollback -- -D warnings

cargo test -p rapier3d-f64 --lib network_rollback -- --test-threads=1

echo "network rollback verification passed"
