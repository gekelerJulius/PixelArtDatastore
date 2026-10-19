#!/usr/bin/env bash
# Start, stop, or check the unattended TODO backlog run.
#
#   ./auto-todo.sh            # start detached; the terminal returns
#   ./auto-todo.sh stop       # stop it
#   ./auto-todo.sh status     # scope state and the last frames
#   ./auto-todo.sh watch      # the run as readable text; Ctrl-C leaves it running
#
# Goal mode is host-side: the RPC command {type:"goal", op:"create", objective}
# is the only way to arm it, and a model has no goal tool in a TUI session - a
# skill is prompt text, so it carries the rules but cannot arm continuation.
# This script is the host, and the one command you type.
#
# Detached for the same reason gpu-job.sh is: a background child of an
# interactive session dies with the session's process group, and nohup does not
# save it. The writer of the stdin FIFO has to outlive the launcher, because
# stdin closing disposes the session, so the driver sleeps inside the scope.
#
# The run is a second agent session on the same model server. Strata's config
# declares no parallel slots, so the two sessions serialize on one slot: start
# the run when you are not driving the TUI, or give it a remote model
# (MODEL=provider/id ./auto-todo.sh), which also unlocks the GPU entries.
set -eu
cd "$(dirname "$0")"
mkdir -p logs
UNIT=pad-autotodo
LOG=logs/auto-todo.log
MODEL=${MODEL:-strata/swift-1.5-iq2_xs}
OBJ=${OBJ:-'Work the TODO.md backlog per /skill:auto-todo, one entry per turn in ranking order. Skip owner-blocked entries, and GPU entries while the driver is a card-served model. Keep TODO.md, the entry files, and the todo list current; commit each finished entry. Continue until every remaining entry is blocked.'}

case ${1:-start} in
  stop)
    systemctl --user stop "$UNIT.scope"
    echo "stopped; log $LOG"
    ;;
  status)
    systemctl --user is-active "$UNIT.scope" || true
    tail -4 "$LOG" 2>/dev/null || true
    ;;
  watch)
    # from the top of the log, so a watch started late still shows the goal
    tail -n +1 -f "$LOG" | python3 -u todo-run-render.py
    ;;
  start)
    if systemctl --user is-active --quiet "$UNIT.scope"; then
      echo "already running; ./auto-todo.sh stop to stop it"
      exit 0
    fi
    fifo=$(mktemp -u /tmp/auto-todo-XXXXXX)
    mkfifo "$fifo"
    # ManagedOOMPreference=omit is safe on THIS scope (a node client, ~500 MB)
    # and must never be added to strata-server.scope: on 2026-10-07 it made
    # oomd skip Strata and kill llama-swap, Konsole, Firefox, plasmashell and
    # kwin instead.
    setsid systemd-run --user --scope -u "$UNIT" --collect \
      -p MemoryMax=8G -p MemorySwapMax=0 -p ManagedOOMPreference=omit \
      bash ./auto-todo-driver.sh "$fifo" "$LOG" "$MODEL" "$OBJ" < /dev/null & disown
    echo "started; log $LOG; ./auto-todo.sh stop to stop it"
    ;;
esac
