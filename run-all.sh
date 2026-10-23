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
mkdir -p logs
PY=.venv/bin/python

# The until-loop is OUTSIDE the scope, and that is the whole point: an
# oom-kill is a scope-level event ("Failed with result 'oom-kill'"), so systemd
# SIGKILLs every remaining member. A restart wrapper running as `bash -c` inside
# the scope dies with the job it was meant to restart - which is exactly what
# happened on the 00:06 kill. Out here the loop survives and re-runs
# systemd-run, which exits nonzero when the scope is killed. Both jobs are
# resumable (pipeline state is columns in the db, harvest() commits per url),
# so a restart costs the in-flight item.
start() {  # name, MemoryMax, cmd...
  local unit=$1 max=$2; shift 2
  systemctl --user is-active --quiet "$unit.scope" && { echo "$unit already up"; return; }
  setsid bash -c '
    unit=$1 max=$2; shift 2
    # `auto` is three quarters of what is available at each (re)start, between
    # 12G and the 64G the fixed wall was: a wall written for an empty 93G box
    # is no wall on the day a guest holds 60G of it, and the kill it was meant
    # to contain becomes the machine-wide one. Inside, util.ram_gb() reads this
    # wall and sizes the pool to it (docs/measured/throughput.md § 14hp).
    wall() { [ "$max" = auto ] && awk "/MemAvailable/{g=int(\$2/1048576*3/4); print (g>64?64:g<12?12:g) \"G\"}" /proc/meminfo || echo "$max"; }
    until systemd-run --user --scope -u "$unit" --collect \
        -p MemoryMax="$(wall)" -p MemorySwapMax=0 -p ManagedOOMPreference=omit \
        "$@"; do
      rc=$?
      # 128+SIGTERM: stop-all.sh (or a plain systemctl stop) asked for this, so
      # the loop has to end too - otherwise the wrapper cheerfully restarts the
      # job the operator just stopped. An oom-kill is SIGKILL/137 and restarts -
      # but only for the process the kernel picked: systemd then fails the scope
      # and SIGTERMs the rest, so a `bash -c "a && b"` chain exits 143 too. That
      # read as a stop and left pad-scrape down for twelve hours (2026-09-15).
      # the sleep: systemd-run returns before journald has the oom line, and
      # the first version of this check ran too early and still read a stop
      [ "$rc" = 143 ] && sleep 3 && ! journalctl --user -u "$unit.scope" --since -2min -q -g oom-kill | grep -q . \
        && { echo "$unit stopped"; break; }
      echo "$unit exited $rc; restarting in 60s"; sleep 60
    done' bash "$unit" "$max" "$@" >> "logs/$unit.log" 2>&1 < /dev/null &
  disown
  echo "$unit started"
}

# 6 workers x 4 GB cap each (RLIMIT_DATA inside), plus the parent: 32G, not 24G.
# The run of oom-kills that made this look too small was caption.prepare
# decoding uncleaned 200-megapixel originals without a ceiling - the parent
# reached 44 GB of anon, and no cap on this line was ever going to be the fix.
# With that capped the parent peaks at 4.4 GB for the same chunk, but 24G was
# still tight enough that four consecutive runs reported exactly "24.0G memory
# peak": that is page cache being reclaimed at the wall, on a 93G box with 83G
# available. 32G was headroom for two lanes at once; with four lanes and a
# 14-worker pool it is 64G (owner, 2026-09-16). The parent is what needs it,
# not the workers: they hold 5.2 GB between them while it held 21-35 GB of anon
# - the embed prefetch, faiss and the per-chunk arrays of three more lanes - and
# at 48G the scope hit its wall 2,733 times in 25 minutes (`memory.events`
# max), reclaiming page cache each time. No oom-kill, but that is throughput
# spent on reclaim. 64G plus the scrapers' 22G still leaves the desktop 7G and
# whatever of the 31G of page cache the kernel gives back.
# `pad run` now works its CPU and GPU stages in two concurrent lanes, so the
# clean workers and the resident torch models are live at the same time rather
# than taking turns. MemoryCurrent reads ~18G and MemoryPeak ~20G against this
# cap, which looks alarming and is not: memory.stat splits it 8G anon / 9.6G
# inactive_file, i.e. page cache from two lanes reading and writing images at
# once. Hitting MemoryMax reclaims that cache long before it kills anything, and
# ManagedOOMPreference=omit already keeps oomd from acting on the PSI. 8G of
# real footprint is what to compare against the cap.
# 14 workers, not 6 (2026-09-16): the six were pinned at 94% each while the
# machine read 55% idle across its 20 cores, with 318k images pending `clean`.
# Two CPU lanes now draw on the one pool (pipeline.STAGES), the GPU lane's parent
# takes ~1.2 cores and the scrapers ~2; the workers run at nice 5 so the desktop
# and llama-server win any contest. The cap moves with them: 14 x the 4 GB
# RLIMIT is a worst case no chunk has approached (a worker's RSS reads 0.2-1.2
# GB), and the ceiling below carries the rest.
export PAD_CLEAN_WORKERS=14 PAD_CLEAN_WORKER_GB=4
# expandable segments keep the caching allocator from fragmenting VRAM across
# the embed/caption stages; pipeline.fits() already holds a stage the card has no room for.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# The WAL backfill that was here went with the SQLite file (docs/redesign.md).
# Postgres checkpoints on its own schedule and no reader can starve it: a long
# snapshot holds dead tuples off vacuum, which is a different problem with a
# different tool (`pg_stat_activity`, `idle_in_transaction_session_timeout`).

# stop-all.sh stops Postgres to hand its 24 GB back; every job below needs it.
systemctl is-active --quiet postgresql@17-main || sudo systemctl start postgresql@17-main

# One process per lane, not four threads in one: the lanes are Python between
# their library calls, and under one GIL embed-image ran 46.8 img/s with the
# card at 77% against 52.3 at 88% as its own process - clean 47.4 -> 60.6
# rows/s over the same 300s (§ 14hp). A single-lane `pad run` exits when its
# lane is idle or has died, so each sits in its own loop; 60s is the idle
# sleep the threads had, and a dead lane now comes back instead of staying
# dead until the next restart.
start pad-pipeline auto bash -c "for l in cpu measure vec gpu; do
  (while :; do $PY -m pad run --lane \$l; sleep 60; done) & done; wait"
# The restart loop this used to carry inline now lives in start(), where it is
# outside the scope and therefore survives an oom-kill. The scrape needs it for
# the same reason it always did: it has died on a transient `database is
# locked`, and harvest() commits per url, so a restart resumes from the `seen`
# table rather than starting over. It exits 0 when the last dump is exhausted,
# which ends the loop.
# The dumps are exhausted (every pass since logged 0 new), so reddit now comes
# from Arctic Shift: the dump subs' 2026 catch-up and the new pixel subs, then
# every post by a known-good author. The fan-art subs were dropped: mostly the
# game's own screenshots (owner, 2026-10-18, docs/measured/bookkeeping.md § 14jk).
# One chain, because both share one API host and its rate limit; each
# step is resumable, so a restart re-pages cheaply off `seen`.
start pad-scrape 8G bash -c "$PY -m pad scrape arctic --sub all --workers 8 \
  && $PY -m pad scrape reddit-authors --workers 8"
# different hosts, so separate jobs: each is throttled per host on its own.
# A walk that reaches its end exits 0, which used to end the job for good and
# leave everything posted afterwards unasked; the loop re-walks, and a re-walk
# skips what `seen` holds. The rechecks re-ask what the old parsers walked past
# (2026-09-15) and skip what they already re-asked.
# 8 workers: the CDN is throttled at 0.1s now, and feature extraction (~108ms
# an image) rides on the workers
start pad-scrape-pixilart 4G bash -c "while $PY -m pad scrape pixilart --workers 8; do sleep 21600; done"
# pixeljoint-authors in the same chain, not its own job: it reads the same
# host, and two processes would each keep their own throttle (entry 109).
start pad-scrape-pixeljoint 4G bash -c "$PY -m pad scrape pixeljoint-recheck --workers 2 \
  && $PY -m pad scrape pixeljoint-authors && while $PY -m pad scrape pixeljoint --workers 2; do sleep 86400; done"
start pad-scrape-spriters 4G bash -c "$PY -m pad scrape spriters-recheck --workers 2 \
  && while $PY -m pad scrape spriters --workers 2; do sleep 86400; done"
# A download that failed for any reason but an answer (404, 410, an archive with
# no image) is asked again a day later, up to scrape.RETRY_TRIES asks (owner,
# 2026-09-15). Its own job, because the walks above run for days before their
# loops come round. It shares their hosts, which doubles a host's rate only for
# the urls retry holds: under 100 a day in the 2026-09-15 logs.
start pad-scrape-retry 2G bash -c "while $PY -m pad scrape retry --workers 4; do sleep 86400; done"
# The dashboard's four materialized views. Its own job for the same reason the
# retry walk is: "an hour has passed" is not a pending set, so it cannot be a
# pipeline stage. They had no refresher at all until 2026-09-19 and had been
# empty since creation - the dashboard read 0 sources and 0 rejects and drew
# blank charts. ~15s an hour, CONCURRENTLY, so no reader blocks.
start pad-dashviews 2G bash -c "while $PY -m pad dashviews; do sleep 3600; done"
# The gate and review tiers had no job until 2026-10-13: the disk reached 0
# bytes free twice in two days with the reject stage retiring most of what
# landed (§ 14ig). At `pad purge`'s own one-day grace; one unlabelled row in
# purge.SAMPLE keeps its file and every labelled one does. Not in the cpu lane
# beside the deterministic tier (pipeline.loop): files() fetches every retired
# row's paths at once, 4.03M of them on the largest gate pass so far, and
# that belongs under its own wall rather than in the lane parent.
start pad-purge 8G bash -c "while $PY -m pad purge --tier gate review --apply; do sleep 86400; done"
# medium's gate was a one-off command, so arrivals scored under RETIRE sat live
# - 311k of the 400k it held back on 2026-10-22 had come in since its first
# pass. Daily, with 20 fresh `:gate` cards dealt from what it is about to
# retire first: those rows wait for their answer, and the bound it recomputes
# (and refuses on, over LOSS) keeps reading arrivals. Not a stage: "a day has
# passed" is not a pending set.
start pad-gate 4G bash -c "while $PY -m pad medium --gate-deck 20 --gate-cut 0.5 \
  && $PY -m pad medium --retire-gate --apply; do sleep 86400; done"
