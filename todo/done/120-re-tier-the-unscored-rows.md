## 120. Re-tier the 3.78M rows that passed the gate as `unscored`

* **Status quo** — `unscored` is the largest tier, **3,783,316 live rows**
  (93% pixilart), and `suspects.PASS` lets it through the gate. 98% of them
  are unscored only because `_iso` dropped every id newer than its cached
  corpus matrix (§ 14hf). They are **84% of `attrs`' and `artist-focus`'
  2.63M backlog** and 86% of `embed-text`'s 4.07M, where the scored rows on
  the same source are 85% reject. `attrs` at 131 rows/min makes that ~14
  days of card, most of it on rows the gate exists to keep out.
* **Improvement** — `_iso` now scores those ids as queries (done, tested),
  so new arrivals tier normally. Left: re-pend the stamped ones,
  `UPDATE images SET tier_at = NULL WHERE state = 'live' AND tier = 'unscored'`
  in 50k-id batches with a commit each (the scrapers write the same table),
  and let the `suspects` stage re-tier them. Yardsticks: `unscored` falls
  under 1% of live; the re-scored rows' tier mix within ±5 points of the
  scored pixilart rows' (85% reject) - a mix far off that says the late
  `emb_iso` is not the same feature the head was fit on; the `attrs` backlog
  falls from 2.63M to ~0.75M (~4 days).
* **Code ready** — yes for the fix; the re-pend is one statement. Kill-gate
  first: re-pend 20,000 rows, time `suspects.tiers` on them (its rate has
  never been read at this size) and read their mix before booking 3.78M.
  Nothing is retired by this: `reject` stays live and only skips the
  captioners (owner's standing call), so it is one UPDATE to undo.
* **Time** — ~15 minutes of work plus the stage's pass (unmeasured; the
  kill-gate prices it). The owner's go is needed only because it moves 3.2M
  rows out of the captioners' queue at once.
