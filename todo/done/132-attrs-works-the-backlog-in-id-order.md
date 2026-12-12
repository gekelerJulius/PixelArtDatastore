# 132. `attrs` works its backlog in id order, and the train tier waits behind it

* **Status quo** — **2026-10-10: `caption-qwen3-vl` now runs ahead of every
  captioner on scene rows, so `attrs` gets no card for ~5.4 days (§ 14hv), and
  whether it follows on those rows is the owner's caption deck.** `attrs.run` orders by `i.id` after `dupes.last()`.
  3,048,017
  rows are pending (2026-10-09); at the 0.96 s a call its own comment quotes
  that is ~34 days of card, in a strict-priority lane where it is last (2 of
  the last 400 logged chunks). The generator cuts every prose length from
  `merged` (`docs/generation/conditioning-text.md`), and a 1% sample puts a
  `merged` caption on 955 of 15,984 train-tier rows, ~6%. Oldest-first spends
  the card on whatever was scraped first, while 76% of live rows are
  `tier = 'reject'`.
* **Improvement** — order by what a training set would take first:
  `dupes.last()`, then `reject_p` ascending (NULLs last), then id.
  `artist-focus` feeds the same rows and takes the same order. It stays an
  ORDER BY, so every row is still reached. Yardstick: `EXPLAIN` shows the
  selection is an index walk and not a sort of the pending set (a partial
  index on `reject_p` under `attrs`' predicate if it is not); the selection
  costs within 0.2 s of today's; and after a day of running the share of
  train-tier rows with `merged` rises faster than the corpus-wide share.
  Report days-to-cover the train tier at the measured rate - if it is still
  months, the question becomes which rows get `attrs` at all.
* **Code ready** — partial: `order=` is already a parameter of the selection.
* **Time** — an hour, plus a day's wait for the read. No card of its own.

**A second key, § 14ht (2026-10-09).** Only the scene model reads a paragraph,
and 28.5% [28.2, 28.9] of the gated pending rows have `bg:scene` P >= 0.5:
~0.90M of 3.15M, ~10 days of the 34. So the order is scene rows first, then
`reject_p`. `bg:scene` is an `image_facts` row, not a column, so the same
yardstick applies harder: the selection must stay an index walk.

**The second key is in, § 14hu (2026-10-09).** `images.scene_p` (revision
0017, written by `bg.scene_score`), `pipeline.BY_SCENE`, a partial index
keyed `(-scene_p), id` under each of `attrs` and `artist-focus`, and the gate
in the runner. `reject_p` as the third key is not in. And the same section
moves this entry's worth: the merge `attrs` writes for the backlog names the
subject less often than the stored vector's nouns (0.609 against 0.696), so
which rows get `attrs` at all is now entry 139's open question 2.

**Closed, § 14ip (2026-10-13).** `reject_p` as a third key is a no-op:
`scene_p` is a float, 1.14 pending rows per distinct value, and a key behind
it only orders ties. Scene rows as a bucket, then `reject_p`, would reach 90%
of `attrs`' 93,920 pending train-tier scene rows in 0.9 days against 5.2, and
`caption-qwen3-vl`'s 56,005 in 3.8 h against 41.5. Not adopted: qwen3-vl's
whole backlog is 48 h, and `attrs` on a scene row is the owner's caption deck
(entry 139, open question 1), where the bucketed key now lives. The premise
moved too: `merged` is on 29.0% of the train tier, not ~6%, and 75.5% of its
scene rows already carry a qwen3-vl caption. The day-after read was never
taken: `attrs` has had no card since § 14hv.
