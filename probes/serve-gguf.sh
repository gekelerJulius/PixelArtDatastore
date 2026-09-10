#!/usr/bin/env bash
# Serve one GGUF challenger on port 8099 for the length of a bench, then stop.
#
# Not an entry in /home/juli/Projects/locag/config/llama-swap.yaml: that config
# serves three live stages off one resident model, and adding a candidate to it
# restarts all three and swaps the card's contents. This is the same
# llama-server behind its own port, so `caption.gguf` (PAD_GGUF_HOST) talks to
# it and nothing else notices.
#
# The binary defaults to `build-new`, not the serving `build`: § 14cc left it
# built at e5a8d43 and kept for exactly this - it carries the architectures the
# 2026-09-05 serving build predates (spark2_5 landed 2026-09-06), and it is
# 2.7% slower at generation, which is a bench caveat and not a reason to
# rebuild. A third build of the same commit is 40 minutes for nothing; this
# note is here because that mistake was made once.
#
#   probes/serve-gguf.sh ~/models/Spark-X2.5-4B/Spark-X2.5-4B-Q8_0.gguf -- \
#       .venv/bin/python -m pad bench caption spark-x2.5-4b --set opus -n 200
#
# Anything after `--` runs against the server and its exit code is this
# script's; the server is killed either way.
set -euo pipefail
BIN=${BIN:-/home/juli/llama.cpp-head/build-new/bin/llama-server}
PORT=${PORT:-8099}
MODEL=$1; shift
MMPROJ=""
if [ "${1:-}" != "--" ]; then MMPROJ="--mmproj $1"; shift; fi
[ "${1:-}" = "--" ] && shift

LOG=logs/serve-gguf.log
# -t 8 --flash-attn on: the same flags the production endpoint runs with, so a
# rate measured here is comparable with attrs's 119-127 rows/min. No -np: a
# challenger is on this port *because* it barely fits, and PAD_GGUF_PARALLEL on
# the client is 1 to match.
taskset -c 0-7 "$BIN" --host 127.0.0.1 --port "$PORT" --jinja --flash-attn on \
  -t 8 -b 2048 -ub 512 -m "$MODEL" $MMPROJ ${GGUF_ARGS:--ngl 99 -c 8192 --cache-ram 0} \
  > "$LOG" 2>&1 &
PID=$!
trap 'kill $PID 2>/dev/null; wait $PID 2>/dev/null' EXIT

for _ in $(seq 1 300); do
  curl -sf "http://127.0.0.1:$PORT/health" >/dev/null && break
  kill -0 $PID 2>/dev/null || { echo "server died, see $LOG"; tail -20 "$LOG"; exit 1; }
  sleep 2
done
echo "serving $(basename "$MODEL") on :$PORT ($(grep -c . "$LOG") log lines)"
"$@"
