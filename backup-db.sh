#!/usr/bin/env bash
# Snapshot of the store every other day, newest-first retention under a cap,
# onto the external disk.
#
# pg_dump -Fc rather than the sqlite VACUUM INTO this used to do: the custom
# format is transactional by construction (one MVCC snapshot, so the pipeline,
# the scraper and the browser can keep writing through it), it compresses
# inline, and pg_restore can take it apart table by table. A filesystem copy of
# $PGDATA would need the server stopped.
#
# Restore (into a fresh database, so the broken one is still there to look at):
#   systemctl --user stop pad-pipeline.scope
#   createdb pad_restored
#   pg_restore -d pad_restored -j 8 /media/juli/Extern/.../pad-<stamp>.dump
#   .venv/bin/python -c 'from pad import pg
#   with pg.engine("postgresql+psycopg://juli@/pad_restored").connect() as c:
#       pg.create_all(c, vectors=False); pg.sync_sequences(c); c.commit()'
#   # then repoint PAD_PG, or: dropdb pad && psql -c 'ALTER DATABASE pad_restored RENAME TO pad'
#
# That middle line is not optional and neither half of it is in the dump
# (2026-09-20, restoring pad-20260919-0432). A dump carries the schema it was
# taken under, so a `dash_*` matview whose columns have since changed comes
# back stale with its old unique index - `idx_dash_facts` on (attr, value,
# source) put a 2,864-byte value in a btree and failed the REFRESH, which is
# what "errors ignored on restore: 2" was; `create_all`'s column guard drops
# and rebuilds it. And COPY carries the ids but never advances the identity
# sequences, so both landed at last_value=1 against max ids of 11.4M and 678k
# and the first `INSERT ... RETURNING id` would have been a UniqueViolation -
# the same bug as the ETL's (docs/measured/bookkeeping.md § 14dz), same fix.
set -euo pipefail

DB="${PAD_PG_DB:-pad}"
# On the external disk, not beside the store: the internal nvme is the thing
# running out of room, and a backup on the same device as its original is not a
# backup of the device anyway.
DIR="${PAD_BACKUP_DIR:-/media/juli/Extern/PixelArtDatastore-backups}"
CAP_GB="${PAD_BACKUP_CAP_GB:-96}"      # snapshots only; the live db is outside it
KEEP_MIN=2                              # never prune below this, whatever the cap

# An unmounted external would otherwise get a directory created on the root
# filesystem and tens of GB written into it - silently, nightly, which is the
# failure the move was made to avoid.
if [ -z "${PAD_BACKUP_DIR:-}" ] &&
   [ "$(df --output=target "$(dirname "$DIR")" | tail -1)" = "/" ]; then
  echo "$(date -Is) $DIR is not on a mounted disk, skipping"; exit 1
fi
mkdir -p "$DIR"
RAW="$DIR/$DB-$(date +%Y%m%d-%H%M).dump"
# a killed pg_dump otherwise leaves a partial file behind that counts against
# the cap while matching the retention pattern - so the next run prunes a *good*
# snapshot to make room for the wreckage
trap 'rm -f "$RAW.part"' EXIT
# -j needs the directory format; -Z3 is where zstd -3 landed on the sqlite file
# and the tradeoff has not changed. The halfvec columns are the bulk and they
# barely compress, so this is ~1x on them and 3x on everything else.
pg_dump -Fc -Z3 -d "$DB" -f "$RAW.part"
mv "$RAW.part" "$RAW"
echo "$(date -Is) wrote $RAW ($(du -h "$RAW" | cut -f1))"

# Prune oldest-first until the directory fits the cap, keeping KEEP_MIN.
# Ordered by *name*, not mtime: the stamp in the filename is the truth about
# which snapshot is older, and a test with skewed mtimes had `ls -t` pick the
# snapshot this run had just written as the oldest thing in the directory.
while :; do
  mapfile -t SNAPS < <(ls -1 "$DIR"/"$DB"-*.dump 2>/dev/null | sort)
  used=$(du -sb "$DIR" | cut -f1)
  (( ${#SNAPS[@]} <= KEEP_MIN )) && break
  (( used <= CAP_GB * 1024 ** 3 )) && break
  old=""                               # oldest that is not the one just written
  for c in "${SNAPS[@]}"; do [ "$c" = "$RAW" ] || { old=$c; break; }; done
  [ -n "$old" ] || break
  echo "$(date -Is) cap ${CAP_GB}G exceeded ($((used / 1024 ** 3))G), removing $old"
  rm -f "$old"
done
