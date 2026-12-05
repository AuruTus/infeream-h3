#!/usr/bin/env bash
set -eu
export PYTORCH_ALLOC_CONF=expandable_segments:True
infeream run --pack "${PACK:?Set PACK to the local H3 model directory}" \
  --prompt "A small red boat on a quiet lake." --seed 31001 --output boat.png --json
