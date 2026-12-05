#!/usr/bin/env bash
set -eu
export PYTORCH_ALLOC_CONF=expandable_segments:True
reference=${1:-boat.png}
size=${2:-1024}
if [[ ! -f "$reference" ]]; then
  echo "Missing $reference. Run examples/generate.sh here first, or pass an RGB PNG matching the square target aspect ratio as the first argument." >&2
  exit 2
fi
infeream run --pack "${PACK:?Set PACK to the local H3 model directory}" \
  --reference-image "$reference" --prompt "Make this a black-and-white photograph." \
  --size "$size" --seed 2026 --output monochrome.png --json
