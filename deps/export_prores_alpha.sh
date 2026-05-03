#!/usr/bin/env bash
# Encode a PNG sequence (BGRA with alpha) to ProRes 4444 for DaVinci / Premiere / FCP.
# Usage: ./export_prores_alpha.sh <alpha_png_dir> <output.mov> [fps]
set -euo pipefail
DIR="${1:?PNG directory required}"
OUT="${2:?output .mov path required}"
FPS="${3:-30}"
if [[ ! -d "$DIR" ]]; then
  echo "Not a directory: $DIR" >&2
  exit 1
fi
ffmpeg -y -framerate "$FPS" -i "$DIR/frame_%06d.png" \
  -c:v prores_ks -profile:v 4444 -pix_fmt yuva444p10le \
  -an "$OUT"
echo "Wrote $OUT"
