#!/usr/bin/env bash
set -eu
export PYTORCH_ALLOC_CONF=expandable_segments:True
infeream run --pack "${PACK:?Set PACK to the local H3 model directory}" \
  --reference-image boat.png --prompt "Make this a black-and-white photograph." \
  --size 512 --seed 2026 --output monochrome.png --json
