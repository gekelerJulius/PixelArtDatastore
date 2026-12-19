#!/usr/bin/env bash
# Run a development GPU job detached from this shell.
#
# Not paranoia: a `pad finetune --build` and the measurement passes before it
# were killed three times partway, and never by anything to do with the job. A
# background child of an interactive session dies with the session's process
# group, and `nohup` does not save it - nohup only ignores SIGHUP. run-all.sh
# already reaches for setsid + systemd-run for the same reason, so this is that
# idiom with a name, for the ad-hoc jobs that are not the pipeline.
#
#   ./gpu-job.sh finetune-build .venv/bin/python -m pad finetune --build
#   journalctl --user -u pad-job-finetune-build -f
set -eu
cd "$(dirname "$0")"
mkdir -p logs
name=$1; shift
# same reason run-all.sh sets it: the caching allocator fragments VRAM across
# a long run, and 12GB has no slack to spare.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# no ManagedOOMPreference=omit, which run-all.sh has: that is safe on proven
# jobs, and a dev job is by definition not one. Omit on Strata (2026-10-07) left
# oomd only the desktop to kill and the box was power-cycled. MemoryMax is the
# cap; under pressure oomd should kill this and nothing else.
setsid systemd-run --user --scope -E PYTORCH_CUDA_ALLOC_CONF -u "pad-job-$name" --collect \
    -p MemoryMax=48G -p MemorySwapMax=0 \
    "$@" >> "logs/pad-job-$name.log" 2>&1 < /dev/null &
disown
echo "pad-job-$name started; log: logs/pad-job-$name.log"
