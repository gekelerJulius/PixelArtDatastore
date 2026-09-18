#!/usr/bin/env bash
# Snapshot of the store's sqlite file every other day, newest-first retention
# under a cap, onto the external disk.
#
# VACUUM INTO rather than `cp`: it is transactional (the pipeline, the scraper
# and the browser all write to this file continuously, so a plain copy is a
# torn one) and it writes a defragmented database, smaller than the live file
# by whatever free pages it carries.
#
# Then zstd -3, because the cap is the binding constraint. Measured on the
# 2026-09-02 snapshot: 21.3 GB -> 6.3 GB (3.4x) in 13 seconds wall on all
# cores, so the 32 GB cap holds 4 snapshots at 7-8 GB each, and the compression
# is not what makes the nightly slow - the 5-minute VACUUM is.
#
# Restore (the snapshot is a plain database once unpacked, not a format):
#   systemctl --user stop pad-pipeline.scope
#   zstd -d /media/juli/Extern/PixelArtDatastore-backups/library-<stamp>.db.zst \
#        -o "$PAD_STORE/restored.db"; cd "$PAD_STORE"
#   mv library.db library.db.broken && mv restored.db library.db
#   rm -f library.db-wal library.db-shm     # they belong to the old file
set -euo pipefail

STORE="${PAD_STORE:-$HOME/Datasets/PixelArtDatastore}"
# On the external disk, not beside the store: the internal nvme is the thing
# running out of room (91% with the scrapers pulling 10k/min), and a backup on
# the same device as its original is not a backup of the device anyway.
DIR="${PAD_BACKUP_DIR:-/media/juli/Extern/PixelArtDatastore-backups}"
# 32 until 2026-09-18, when one snapshot became 21 GB: the corpus went from
# 690k images to 6.6M and the compressed file with it (6.3 GB on 2026-09-15).
# At 32 the cap could not hold KEEP_MIN and was pruning to two files it then
# exceeded anyway, which is a cap that only deletes. The external is 3.7 TB.
CAP_GB="${PAD_BACKUP_CAP_GB:-96}"      # snapshots only; the live db is outside it
KEEP_MIN=2                              # never prune below this, whatever the cap

# An unmounted external would otherwise get a directory created on the root
# filesystem and 7 GB written into it - silently, nightly, which is the failure
# the move was made to avoid.
if [ -z "${PAD_BACKUP_DIR:-}" ] &&
   [ "$(df --output=target "$(dirname "$DIR")" | tail -1)" = "/" ]; then
  echo "$(date -Is) $DIR is not on a mounted disk, skipping"; exit 1
fi
mkdir -p "$DIR"
# staged on the local disk and compressed onto the external: VACUUM INTO writes
# 30 GB of small random writes, which is minutes on ntfs-3g and seconds here
RAW="$STORE/library-$(date +%Y%m%d-%H%M).db"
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
zstd -3 -T0 -q --rm "$RAW" -o "$DIR/$(basename "$RAW").zst"   # --rm after the .zst
RAW="$DIR/$(basename "$RAW")"              # the retention loop works on the .zst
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
