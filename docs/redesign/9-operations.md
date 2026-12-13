# 9. Operations


* **Data directory on `/dev/nvme0n1p2`**, reformatted ext4 — a second NVMe, so
  the database stops sharing a spindle with 1.34 TB of image files that four
  scrapers write to continuously. This is a throughput win the current design
  cannot have at all.
* **Tuning**, for 93 GB RAM / 20 cores: `shared_buffers=24GB`,
  `effective_cache_size=64GB`, `work_mem` sized per-connection not globally,
  `max_parallel_workers_per_gather=4`, `maintenance_work_mem=8GB` for the
  index builds. Autovacuum tuned *up* for `images` — 6.6M rows under constant
  UPDATE is exactly the workload that bloats if it is left at defaults.
* **Backups to the 3.6 TB Toshiba**: `pg_basebackup` + WAL archiving, so
  backups stop living on the disk they protect against. `backup-db.sh` is
  rewritten, not ported. (As built: `pg_dump -Fc -Z3` nightly, no WAL archiving.)
* **Alembic** replaces `pad migrate` / `db.StaleSchema` / the hand-rolled
  `ADDED_COLUMNS` list and its schema hash.
