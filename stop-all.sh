#!/usr/bin/env bash
# Stop both jobs from run-all.sh and wait until their cgroups are really gone,
# so the shutdown after this isn't racing a torch process still flushing.
#
# `systemctl stop` on a scope SIGTERMs every member (the bash until-loop in
# pad-scrape included, so it doesn't restart) and SIGKILLs stragglers after
# TimeoutStopSec. Neither job installs a signal handler, but both are
# resumable: harvest() commits per url and the pipeline tracks its state in
# the db, so a hard stop costs at most the in-flight item.
set -eu

for unit in pad-pipeline pad-scrape pad-scrape-retry pad-scrape-pixilart pad-scrape-pixeljoint pad-scrape-spriters pad-dashviews pad-purge pad-gate; do
  if systemctl --user is-active --quiet "$unit.scope"; then
    echo "stopping $unit..."
    systemctl --user stop "$unit.scope" || true
  else
    echo "$unit not running"
  fi
done

# --collect units vanish on stop; poll rather than trust the return.
for _ in $(seq 30); do
  systemctl --user is-active --quiet pad-pipeline.scope pad-scrape.scope pad-scrape-retry.scope pad-scrape-pixilart.scope pad-scrape-pixeljoint.scope pad-scrape-spriters.scope pad-dashviews.scope pad-purge.scope pad-gate.scope || break
  sleep 1
done

pgrep -u "$USER" -f 'pad (run|scrape)' >/dev/null &&
  { echo "WARNING: pad processes still alive:"; pgrep -au "$USER" -f 'pad (run|scrape)'; exit 1; }

# Postgres last, once nothing writes to it: its shared_buffers are 24 GB of
# shmem that stay resident with no client, and that is what got Strata (the
# 40 GB local LLM) killed by systemd-oomd on its load (2026-10-07). A stop, not
# `systemctl freeze`: a frozen cgroup still holds every page. A system unit, so
# it asks for sudo; run-all.sh starts it again.
# KEEP_PG=1 (pad-down): the jobs only; pg-down stops Postgres on its own.
if [ -z "${KEEP_PG:-}" ] && systemctl is-active --quiet postgresql@17-main; then
  echo "stopping postgres..."
  sudo systemctl stop postgresql@17-main
fi

[ -n "${KEEP_PG:-}" ] && echo "pad jobs stopped (Postgres left running)" || echo "all stopped - safe to shut down"
