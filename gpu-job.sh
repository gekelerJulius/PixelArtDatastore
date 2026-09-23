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
setsid systemd-run --user --scope -E PYTORCH_CUDA_ALLOC_CONF -u "pad-job-$name" --collect \
    -p MemoryMax=48G -p MemorySwapMax=0 -p ManagedOOMPreference=omit \
    "$@" >> "logs/pad-job-$name.log" 2>&1 < /dev/null &
disown
echo "pad-job-$name started; log: logs/pad-job-$name.log"
