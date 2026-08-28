#!/usr/bin/env bash
# Start (or restart) the two long-running jobs with hard ceilings.
#
# MemorySwapMax=0 is the point: the freeze was the desktop swapping, not an OOM
# kill. With swap off for these scopes an overshoot kills the job's cgroup and
# leaves the machine (and the IDE) alone.
#
# No MemoryHigh: it throttled the pipeline into permanent reclaim at 12G (most
# of it reclaimable page cache, on a 93G box with 79G free), and that PSI is
# what systemd-oomd kills on - it took the job down at 83% user-slice pressure
# while the machine was nowhere near out of memory. ManagedOOMPreference=omit
# keeps oomd out of it entirely: MemoryMax is the ceiling, and hitting it is a
# kernel kill contained to the cgroup, which is what we asked for.
set -eu
cd "$(dirname "$0")"
PY=.venv/bin/python

start() {  # name, MemoryMax, cmd...
  local unit=$1 max=$2; shift 2
  systemctl --user is-active --quiet "$unit.scope" && { echo "$unit already up"; return; }
  setsid systemd-run --user --scope -u "$unit" --collect \
    -p MemoryMax="$max" -p MemorySwapMax=0 -p ManagedOOMPreference=omit \
    "$@" >> "$unit.log" 2>&1 < /dev/null &
  disown
  echo "$unit started"
}

# 6 workers x 4 GB cap each (RLIMIT_AS inside), plus the parent: 24G is slack.
# `pad run` now works its CPU and GPU stages in two concurrent lanes, so the
# clean workers and the resident torch models are live at the same time rather
# than taking turns. MemoryCurrent reads ~18G and MemoryPeak ~20G against this
# cap, which looks alarming and is not: memory.stat splits it 8G anon / 9.6G
# inactive_file, i.e. page cache from two lanes reading and writing images at
# once. Hitting MemoryMax reclaims that cache long before it kills anything, and
# ManagedOOMPreference=omit already keeps oomd from acting on the PSI. 8G of
# real footprint is what to compare against 24G.
export PAD_CLEAN_WORKERS=6 PAD_CLEAN_WORKER_GB=4
# expandable segments keep the caching allocator from fragmenting VRAM across
# the embed/caption stages; gpu_busy() already yields the card to anyone else.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

start pad-pipeline 24G $PY -m pad run
# `until ...; do sleep; done`, not a bare command: the scrape has died on a
# transient `database is locked` before, and harvest() commits per url, so a
# restart resumes from the `seen` table rather than starting over. The loop
# ends on its own when the last dump is exhausted (exit 0).
# --sub all walks every *_submissions.zst in the dump directory; the previous
# run finished PixelArt alone and then correctly exited, which read as "DOWN".
start pad-scrape    8G /bin/bash -c \
  'until "$1" -m pad scrape reddit-dump --sub all --workers 8; do
     echo "scrape exited $?; resuming in 60s"; sleep 60
   done' bash "$PY"
