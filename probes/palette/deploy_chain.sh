#!/bin/bash
# The deploy chain (owner, 2026-12-10, part 35): the arp3c AR prior, cells at T 0.8, caption guidance 2 on its cells
# and palette; A hold1, revise 0.3; B bmshare1, T 0.3, merge, revise 0.1. e2e_read.py's arm both. A later flag
# overrides the one here (--cfg 1.5, --seeds 100); A=, B=, SCENE= swap a stage.
#   probes/palette/deploy_chain.sh OUT [e2e_read.py flags]
cd "$(dirname "$0")/../.." || exit 1
AR=1 SCENE=${SCENE:-scratchpad/arp3c/final} exec env -u PYTHONPATH .venv/bin/python probes/palette/e2e_read.py \
    "${A:-scratchpad/hold1/best.pt}" "${B:-scratchpad/bmshare1/best.pt}" "$1" --arms both --seeds 100,200,300,400 \
    --cold "" --temp 0.8 --cfg 2.0 --revise 0.3 --merge --btemp 0.3 --brevise 0.1 "${@:2}"
