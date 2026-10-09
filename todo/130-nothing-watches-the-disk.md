## 130. Nothing watches the disk, and nothing purges on its own

* **Status quo** — the nvme is 92% full with 302 GB free (2026-10-09), the
  store is 2.2 TB, and pixilart has landed 310-430k images a day since
  2026-10-07. At ~78 KB a pixilart file (525 GB over 6.75M rows) that is
  25-33 GB a day gross, so about ten days of headroom. The `reject` stage
  retires most of what arrives, but `pad purge` is run by hand: it is in
  neither `run-all.sh` nor the pipeline, and no scraper or `status.py` reads
  free space. A full disk stops Postgres, not just the scrapers.
* **Improvement** — two parts. (1) the scrapers stop landing below a free-space
  floor (`shutil.disk_usage`, checked per batch) and `./status.py` prints free
  space and days-to-full at the 24h landing rate. (2) `pad purge` as a daily
  job in `run-all.sh`, on the tiers it already purges and its existing
  one-day age rule. Yardstick: a scraper started with the floor set above
  today's free space lands 0 files and says why; after a week of normal
  running, free space is flat within the live rows' own bytes
  (landed bytes x the share still live).
* **Code ready** — partial: `purge.files` and its tiers exist and are
  reversible by row; the floor, the status line and the job are not written.
* **Time** — an hour. No card.
