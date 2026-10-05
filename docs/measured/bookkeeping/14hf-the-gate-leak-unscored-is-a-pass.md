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
