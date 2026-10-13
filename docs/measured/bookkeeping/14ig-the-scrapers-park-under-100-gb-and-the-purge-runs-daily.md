# § 14ig The scrapers park under 100 GB free, and the purge runs daily

2026-10-13. Entry 130. The disk reached 0 bytes free on 2026-10-11 and again
on 2026-10-12, and four hand-run purges took it from there to 1.9 TB free:

| purge | freed | free after |
|---|---|---|
| gate, review, deterministic (2026-10-12) | 605.2 GB | 630 GB, 82% full |
| the same tiers that night, and cold data moved to the external disk | 463.5 GB | 1.4 TB, 61% |
| the 4.03M files the 0.55 cuts retired (§ 14if) | 455.2 GB | 1.8 TB, 48% |
| the 267,776 files spriters' 0.40 cut retired | 76.2 GB | 1.9 TB, 46% |

Every one kept one unlabelled row in `purge.SAMPLE` = 500 and every labelled
row. Nothing made the next one happen, so three things now do.

**The floor.** `scrape.room()` blocks while the store's disk has under
`scrape.FLOOR_GB` = 100 GB free (the owner's number; `PAD_DISK_FLOOR_GB`
overrides it) and says so every ten minutes. `harvest` asks it before a url
goes to a worker, so what is in flight still lands and nothing new starts.
It waits rather than exits because `run-all.sh` restarts a non-zero exit in
60s and ends a zero one for good. Yardstick: `pad scrape pixilart` started
with the floor at 99,999 GB against 1,882 GB free landed 0 rows in 240s
(`max(id)` unchanged) and printed `disk: 1882 GB free, under the 99999 GB
floor; not landing`. `tests/test_scrape.py` holds the same thing offline.

**The status line.** `./status.py` prints free space, the bytes landed in the
last 24h and the days to the floor at that rate:

    disk           1,882 GB free, 154.1 GB/day landed: 12 days to the 100 GB floor

That rate is gross, the `bytes` of every row added, before the reject stage
retires most of them and the purge takes the files back. It is also five
times the 25-33 GB a day the entry was written on: reddit-authors alone
landed 152.8 GB in 101,318 rows (1.5 MB a file), pixilart 0.7 GB in 15,859.
So 100 GB is 16 hours of landing, not days of it, and the floor is a stop
rather than headroom.

**The job.** `pad-purge` in `run-all.sh` runs `pad purge --tier gate review
--apply` once a day at the one-day grace, in its own 8G scope; the
deterministic tier already goes daily on the cpu lane (§ 14id). Its first
run freed 0.0 GB, the hand purges having taken everything older than a day.

Not read yet: the entry's second yardstick, free space flat over a week of
normal running within the live rows' own bytes. The status line shows it.
