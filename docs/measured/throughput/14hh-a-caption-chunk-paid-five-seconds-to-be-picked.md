# § 14hh. A captioner chunk paid ~5s to be picked, and `emb_text` has no reader in the pipeline (2026-10-05)

TODO entries 121 and 122. From `logs/pad-pipeline.log` (the lines carry a time
and no date; these are the run that ended 2026-10-05) and a grep of `pad/`.

**Chunk overhead.** `caption-wd-tagger` logged 256-row chunks at **9.2s
apiece, 28 rows/s**, where its compiled forward pass is 58-62 img/s
(§ 14h, architecture.md § 6): ~4.4s of card behind ~4.8s of pending select,
`dupes.last` ordering and lane probing per chunk. `caption-florence2`'s 26.5s
chunk paid the same ~5s, 19% of it (9.7 rows/s). Every other GPU runner already takes several chunks a call for this
reason (§ 14dw); the two captioners took one. Now florence2 takes 4 and the
tagger 8 (`pipeline._caption(chunks=)`). Expected: the tagger near 50 rows/s
and florence2 near 11.5 (26.5s of work less ~5s of picking, per 256 rows). Unmeasured until the pipeline is back
(the card is held by another job); entry 122 holds the check.

Other rates on the same log, for the backlog prices in TODO.md: `attrs` 256
rows / 117s = **131 rows/min**, `embed-text` ~116 rows/s, `align` ~500 rows/s.

**`emb_text`'s readers.** `embed.search()` maps `emb_image` to the
`pixel_nouns` text tower, so `pad search` does not read `emb_text` unless told
`--on emb_text`. The rest: the manual `pad dupes` semantic mode and
`pad outliers --iso` (`cap_iso`), which `suspects` lists in `SKIP`. No stage,
head or gate reads it, and `attrs` deletes a row's `emb_text` on every
re-merge, so it re-pends behind the slowest stage. `embed-text` held
4,071,540 pending rows (86% of them entry 120's leak), ~10h of card in the
GPU lane's strict priority, ahead of `artist-focus` and `attrs`.

**Retired (2026-10-05, TODO entry 121).** After § 14hf's re-tier the stage
still held 4,062,890 pending, because it is not in `pg.GATED`: captions of
rows that are now `reject` stay pending for it. It is out of
`pipeline.STAGES`; the table, its `pg.PENDING` predicate and
`embed.run_texts` stay, and `pad embed text` fills it on demand. Back in
`GATED` it would be ~0.6M rows, if caption-side search or `cap_iso` as a
suspects feature ever earns it.
