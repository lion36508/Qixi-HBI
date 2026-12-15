#!/usr/bin/env bash
set -euo pipefail

ROOT="$(git rev-parse --show-toplevel 2>/dev/null || cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

git submodule sync --recursive
git submodule update --init --recursive --depth 1

echo
echo "QIXI-HBI upstream source status:"
git submodule status --recursive
