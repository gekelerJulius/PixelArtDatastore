#!/usr/bin/env bash
# TODO entry 0: qwen3-vl over the five slices where it measurably wins, in the
# order images x per-image gain gives (not either column alone). One job, so a
# slice boundary never pays a model load twice.
set -u
cd "$(dirname "$0")"
for s in "reddit:IndieDev" "reddit:gamedevscreens" "freepixel" "itch" "searx:pixel art"; do
  echo "=== $s $(date -Is)"
  .venv/bin/python -m pad caption qwen3-vl \
    --where "source = '$s' AND clean_path IS NOT NULL" || echo "!! $s exited $?"
done
echo "=== all slices done $(date -Is)"
