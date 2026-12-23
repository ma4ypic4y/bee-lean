#!/usr/bin/env bash
# Run from the source checkout with Rust 1.99.1 and its llvm-tools-preview component.
# Pass the Lake export produced by Lean v4.36.0, leanexport Lake > lake.ndjson
set -euo pipefail
cd "$(dirname "$0")/.."
input=$(realpath "${1:?expected a Lake export}")
expected=8f8ca42106ab5133a6a708efdb516316e9f4a65745c732adddc56fed0a37b61c
test "$(sha256sum "$input" | cut -d' ' -f1)" = "$expected" || { echo "Lake digest mismatch" >&2; exit 1; }
tools=$(rustc --print sysroot)/lib/rustlib/x86_64-unknown-linux-gnu/bin
mkdir -p target
dir=$(mktemp -d "$PWD/target/profile.XXXXXXXX")
export RUSTC_FORCE_RUSTC_VERSION="1.100.0 (0ef1bc386 2026-11-09)"
rustc --edition 2021 -C opt-level=3 -C debuginfo=1 -C codegen-units=1 -C target-cpu=x86-64-v3 \
    -C relocation-model=static -C llvm-args=-inline-threshold=2000 -C profile-generate="$dir" \
    -o "$dir/instrumented" src/main.rs
LLVM_PROFILE_FILE="$dir/lake.profraw" "$dir/instrumented" "$input"
"$tools/llvm-profdata" merge -o "$dir/lake.profdata" "$dir/lake.profraw"
echo "Profile saved to $dir/lake.profdata"
