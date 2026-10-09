## 136. Retire the `suspects` stage: the reject model replaced it

* **Status quo** — `suspects.tiers` ran in the vec lane on every
  arrival (stage 4c, `BATCH_FLOOR` 512) until 2026-10-09 and wrote
  `images.tier`, which has gated nothing since 2026-10-07: `pg.gate_sql()` does not read it, and a
  train set is to be a low cut on `reject_p`. Its label is "not certified
  clean" on 6.8M of 8.9M live rows. Keeping it costs a lane slot the gate's
  other stages wait behind, the `emb_iso` isolation matrix (98.3% of live rows; the
  66% that failed `suspects --train` on 2026-10-09 was the guard counting
  retired rows, fixed)
  and a training path that was OOM-killed at 50 GB the same morning after
  scoring 17.8M images. Owner's call, 2026-10-09: retire it entirely.
* **Improvement** — `suspects` left `pipeline.STAGES` on 2026-10-09
  (docs/measured/throughput.md § 14hp), so the lane slot is free and nothing
  writes `tier` on arrival any more. What remains: take it out of `pg.PENDING`
  and its partial index (one Alembic revision), and stop writing `tier` and
  `tier_at`. Nothing is deleted: the column, the `suspects:tier` facts and
  the frozen rounds stay as history, and the gate-grading decks
  (suspects / holdout / rejectlike) keep working off what is stored. Every
  reader of `tier` moves to `reject_p` or goes: `browse`'s filters and
  dashboards, `status.py`'s pending line, entry 50 (already rewritten as the cut on
  `reject_p` a generator certifies) and entry 132's read. Check whether
  anything but `suspects` still needs `emb_iso`; if not, `pad outliers --iso`
  leaves the routine too. Yardstick: the vec lane's time to clear `arrival`,
  `medium` and `reject` on a 100k-row burst before and after (the standalone
  rate, with the lane log beside it); `grep` finds no reader of
  `images.tier` outside history views; offline suite and `-m store` pass;
  the docs' stage tables and CLAUDE.md's gate paragraph say so.
* **Code ready** — no; it is removal. `tests/test_suspects*` shrink to the
  decks that remain.
* **Time** — ~3h. No card.
