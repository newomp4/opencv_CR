#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"
mkdir -p deps/.matplotlib deps/.cache
export MPLCONFIGDIR="$ROOT/deps/.matplotlib"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$ROOT/deps/.cache}"
# shellcheck disable=SC1091
source venv/bin/activate
exec python scripts/count_billboard_v2.py --config config/v2.yaml "$@"
