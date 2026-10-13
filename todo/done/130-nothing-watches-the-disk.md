## 130. Nothing watches the disk, and nothing purges on its own

* **Status quo** — the nvme is 92% full with 302 GB free (2026-10-09), the
  store is 2.2 TB, and pixilart has landed 310-430k images a day since
  2026-10-07. At ~78 KB a pixilart file (525 GB over 6.75M rows) that is
  25-33 GB a day gross, so about ten days of headroom. The `reject` stage
  retires most of what arrives, but `pad purge` is run by hand: it is in
  neither `run-all.sh` nor the pipeline, and no scraper or `status.py` reads
  free space. A full disk stops Postgres, not just the scrapers. It reached
  0 bytes free on 2026-10-12; `pad purge --tier gate review deterministic
  --apply` freed 605.2 GB by hand (630 GB free, 82%), keeping one unlabelled
  row in `purge.SAMPLE` = 500 (9,164 gate files, 1.2 GB) and every labelled one.
  A second purge the same night freed 463.5 GB, and `library.db`,
  `library.db-captions`, `visreg`, `/srv/movies` and `/srv/tv` moved to
  `/media/juli/Extern` behind symlinks: 1.4 TB free, 61% (2026-10-13). A
  third purge freed 455.2 GB from the 4.03M files the 0.55 cuts retired
  (`--grace '0 hours'`, same 1-in-500 sample): 1.8 TB free, 48% (2026-10-13).
  A fourth freed 76.2 GB from the 267,776 files spriters' 0.40 cut retired
  the same day: 1.9 TB free, 46%.
* **Done 2026-10-13** (§ 14ig) — `scrape.room()` parks every scraper under
  `scrape.FLOOR_GB` = 100 (the owner's number), `./status.py` prints free
  space, the 24h landed bytes and days to the floor, and `pad-purge` in
  `run-all.sh` purges the gate and review tiers daily beside the cpu lane's
  deterministic pass. The second yardstick (free space flat over a week) is
  not read yet; the status line is where it shows.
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
