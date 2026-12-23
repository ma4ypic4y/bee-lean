#!/usr/bin/env bash
# Build the candidate in this checkout and check a local Lean export.
set -euo pipefail
input=$(realpath "${1:?pass the path to a lean4export NDJSON file}")
cd "$(dirname "$0")/.."
bash build.sh
exec ./run "$input"
