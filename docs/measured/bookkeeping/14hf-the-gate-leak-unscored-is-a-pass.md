# § 14hf. 3.78M live rows passed the gate as `unscored` because nothing could score them (2026-10-05)

TODO entry 120. Read off the live store with the pipeline down; a 1-in-20
id sample for the per-stage shares (`id % 20 = 0`, so each count is x20).

**The shape.** `suspects.PASS = ("train", "kept", "unscored")`: `unscored`
is meant for the handful of rows a missing measurement leaves without a
score, and lets them through rather than strand them. On 2026-10-05 it was
the largest tier in the corpus:

| tier | live rows |
|---|---|
| unscored | **3,783,316** |
| reject | 3,196,905 |
| train | 824,858 |
| middle | 57,834 |
| kept | 3,301 |

3,522,787 of the unscored are pixilart and 190,437 spriters. Their `tier_at`
runs 2026-09-18 -> 10-04, i.e. every arrival since the suspects matrix was
first cached by a long-lived process.

**The cause.** `tiers()` requires every non-`SKIP` feature, and `emb_iso` is
one. `_iso` scores isolation against a corpus matrix read once per process,
and an id that was not a row of that matrix was *dropped*, not scored, by
design ("an id with no row in the matrix has no isolation to write"). Every
arrival after the matrix was read is such an id. **37,446 of 38,073 sampled
unscored rows (98%) have `emb_iso` NULL**; the other 2% miss some other
column, which is what `unscored` was for.

**What it cost.** The rows that *were* scored on the same source are 85%
reject (pixilart, `pix_conf >= 0.05`, 10% sample: reject 190,809, train
26,269), and the unscored ones look like them (pix_conf median 0.968,
reject_p median 0.54). So the LLM lanes have been spending most of their card
on rows the gate exists to keep out:

| stage | pending (gated) | of which `unscored` |
|---|---|---|
| attrs | 2,634,840 | **2,214,380 (84%)** |
| artist-focus | 2,624,640 | 2,214,280 (84%) |
| embed-text | 4,071,540 | 3,513,380 (86%) |

At `attrs`' logged 131 rows/min the attrs backlog is ~14 days of card. If the
unscored rows tier like the scored pixilart rows (~85% reject), about 0.75M
remain: **~4 days**.

**The fix** (`suspects._iso`): an id with no row in the cached matrix is read
from `emb_image` and scored as a query against the matrix
(`dupes.topk_sim(q=)`), with no self-exclusion because it is not a row of it.
`tests/test_dupes.py::test_topk_sim_query_outside_the_matrix` holds the
query form to the row form. The 3.78M already stamped `unscored` keep their
`tier_at` and will not re-pend on their own; re-pending them is entry 120.

**The kill-gate (2026-10-05, `probes/retier_unscored.py trial`).** 20,000
random unscored rows re-pended and re-tiered with the pipeline down: all left
the pending set, and the 18,624 pixilart among them tiered **reject 83.4%
[0.828, 0.839]**, train 15.2%, middle 1.4%, unscored 7 - against 87.0% reject
on the already-scored pixilart rows (`pix_conf >= 0.05`, 1-in-50 sample:
38,445 / 44,183). 3.6 points, inside entry 120's ±5, so the late `emb_iso` is
the feature the head was fit on. Spriters 51.3% reject, r/PixelArt 67.4%.
The trial's 600s was mostly the one-off corpus read; in the full pass a
50,000-row batch costs **~106s to tier plus ~45s to re-pend** (one UPDATE;
it is the partial indexes), so 3.76M rows is ~2.5h.

**The pass (`probes/retier_unscored.py all`).** 3,763,331 rows in 76
batches, **117 min**, every batch 0 left pending. Pixilart tiered reject
2,927,427 of 3,504,170 (83.5%), train 527,043; spriters reject 91,030 of
189,444 (48.1%). After it, live tiers are reject 6,276,685, train 1,471,750,
middle 112,195, kept 3,340, **unscored 2,316** (0.03% of live). Gated
pending: `attrs` **638,886** (from 2.63M), `artist-focus` 634,266,
`caption-wd-tagger` 701,526, `caption-florence2` 228,969. `embed-text` is
still 4,062,890 - it is not gated, so entry 121 retired it from the pipeline
the same day (§ 14hh).
