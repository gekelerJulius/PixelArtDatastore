#!/usr/bin/env bash
# Daily snapshot of the store's sqlite file, newest-first retention under a cap.
#
# VACUUM INTO rather than `cp`: it is transactional (the pipeline, the scraper
# and the browser all write to this file continuously, so a plain copy is a
# torn one) and it writes a defragmented database, smaller than the live file
# by whatever free pages it carries.
#
# Then zstd -3, because the cap is the binding constraint. Measured on the
# 2026-09-02 snapshot: 21.3 GB -> 6.3 GB (3.4x) in 13 seconds wall on all
# cores, so the cap holds ~11 days of history instead of 3, and the compression
# is not what makes the nightly slow - the 5-minute VACUUM is.
#
# Restore (the snapshot is a plain database once unpacked, not a format):
#   systemctl --user stop pad-pipeline.scope
#   cd "$PAD_STORE"; zstd -d backups/library-<stamp>.db.zst -o restored.db
#   mv library.db library.db.broken && mv restored.db library.db
#   rm -f library.db-wal library.db-shm     # they belong to the old file
set -euo pipefail

STORE="${PAD_STORE:-$HOME/Datasets/PixelArtDatastore}"
DIR="$STORE/backups"
CAP_GB="${PAD_BACKUP_CAP_GB:-72}"      # snapshots only; the live db is outside it
KEEP_MIN=2                              # never prune below this, whatever the cap

mkdir -p "$DIR"
RAW="$DIR/library-$(date +%Y%m%d-%H%M).db"
# a failed VACUUM or a killed zstd otherwise leaves 20 GB of intermediate
# behind, and it counts against the cap while matching no retention pattern -
# so the next run prunes a *good* snapshot to make room for the wreckage
trap 'rm -f "$RAW" "$RAW-journal"' EXIT
python3 - "$STORE/library.db" "$RAW" <<'PY'
import sqlite3, sys
db = sqlite3.connect(sys.argv[1])
db.execute("PRAGMA busy_timeout=600000")   # the pipeline is mid-commit, wait it out
db.execute("VACUUM INTO ?", (sys.argv[2],))
PY
zstd -3 -T0 -q --rm "$RAW"                 # --rm only after it has written the .zst
echo "$(date -Is) wrote $RAW.zst ($(du -h "$RAW.zst" | cut -f1))"

# Prune oldest-first until the directory fits the cap, keeping KEEP_MIN.
# Ordered by *name*, not mtime: the stamp in the filename is the truth about
# which snapshot is older, and a test with skewed mtimes had `ls -t` pick the
# snapshot this run had just written as the oldest thing in the directory.
while :; do
  mapfile -t SNAPS < <(ls -1 "$DIR"/library-*.db.zst 2>/dev/null | sort)
  used=$(du -sb "$DIR" | cut -f1)
  (( ${#SNAPS[@]} <= KEEP_MIN )) && break
  (( used <= CAP_GB * 1024 ** 3 )) && break
  old=""                               # oldest that is not the one just written
  for c in "${SNAPS[@]}"; do [ "$c" = "$RAW.zst" ] || { old=$c; break; }; done
  [ -n "$old" ] || break
  echo "$(date -Is) cap ${CAP_GB}G exceeded ($((used / 1024 ** 3))G), removing $old"
  rm -f "$old"
done
