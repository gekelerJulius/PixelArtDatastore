#!/usr/bin/env bash
# Inside the pad-autotodo scope: launch omp in RPC mode, arm goal mode, submit
# the skill prompt, then stay alive.
#
# fd 3 is the only writer of the stdin FIFO, so the session disposes the moment
# this process exits - that is why the launcher cannot write the commands and
# return, and why the driver sleeps here for the run's lifetime.
set -uo pipefail
fifo=$1 log=$2 model=$3 obj=$4
omp --mode rpc --model "$model" <"$fifo" >>"$log" 2>&1 &
p=$!
exec 3>"$fifo"
printf '{"id":"p1","type":"negotiate_protocol","protocolVersion":2}\n' >&3
printf '{"id":"g1","type":"goal","op":"create","objective":"%s"}\n' "$obj" >&3
printf '{"id":"q1","type":"prompt","message":"/skill:auto-todo"}\n' >&3
wait "$p"
