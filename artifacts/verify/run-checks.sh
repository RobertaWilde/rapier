#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

export CARGO_HOME="${CARGO_HOME:-/home/dev/.cargo}"
export RUSTUP_HOME="${RUSTUP_HOME:-/home/dev/.rustup}"
if [[ -x "${RUSTUP_HOME}/toolchains/1.97.1-x86_64-unknown-linux-gnu/bin/cargo" ]]; then
  export PATH="${RUSTUP_HOME}/toolchains/1.97.1-x86_64-unknown-linux-gnu/bin:${PATH}"
fi
export CARGO_NET_OFFLINE=true

cd "${ROOT}"

cargo test -p rapier3d --lib streaming_sync -- --test-threads=1

STREAMING_SYNC_REPORT=1 \
STREAMING_SYNC_STRICT_TIMING=1 \
  cargo test -p rapier3d --features serde-serialize \
    --test streaming_network_sync \
    -- --test-threads=1

cargo clippy -p rapier3d --lib --features serde-serialize -- -D warnings
cargo clippy -p rapier3d --test streaming_network_sync --features serde-serialize -- -D warnings
cargo check -p rapier3d-f64

echo "streaming_sync verification passed"
