#!/usr/bin/env bash
# Start the unattended TODO backlog run and watch it in this terminal.
#
#   ./todo-run.sh
#   MODEL=anthropic/claude-… ./todo-run.sh    # remote driver, unlocks GPU entries
#   OBJ='…' ./todo-run.sh                     # override the objective
#
# Ctrl-C stops the run: the whole pipeline is one foreground process group.
#
# RPC is the only transport with a host-side goal command
# ({type:"goal", op:"create", objective}), which is what arms continuation - a
# model has no goal tool in a TUI session, so a skill can carry the rules but
# cannot arm itself. `cat` keeps stdin open for the run's lifetime: stdin
# closing disposes the session, so the commands cannot be written and dropped.
# The renderer turns RPC JSONL frames into the text you want to read.
set -uo pipefail
cd "$(dirname "$0")"
MODEL=${MODEL:-strata/swift-1.5-iq2_xs}
OBJ=${OBJ:-'Work the TODO.md backlog per /skill:auto-todo, one entry per turn in ranking order. Skip owner-blocked entries, and GPU entries while the driver is a card-served model. Keep TODO.md, the entry files, and the todo list current; commit each finished entry. Continue until every remaining entry is blocked.'}

{
  printf '{"id":"p1","type":"negotiate_protocol","protocolVersion":2}\n'
  printf '{"id":"g1","type":"goal","op":"create","objective":"%s"}\n' "$OBJ"
  printf '{"id":"q1","type":"prompt","message":"/skill:auto-todo"}\n'
  cat
} | omp --mode rpc --model "$MODEL" | python3 -u todo-run-render.py
