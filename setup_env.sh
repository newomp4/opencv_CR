#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"
mkdir -p deps/.matplotlib deps/.cache
if [[ ! -d "venv" ]]; then
  python3 -m venv venv
fi
# shellcheck disable=SC1091
source venv/bin/activate
export MPLCONFIGDIR="$ROOT/deps/.matplotlib"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$ROOT/deps/.cache}"
python -m pip install --upgrade pip
python -m pip install -r deps/requirements.txt
echo "Done. Activate with: source $(pwd)/venv/bin/activate"
echo "Tip: use ./run.sh to run the counter with MPLCONFIGDIR set."
