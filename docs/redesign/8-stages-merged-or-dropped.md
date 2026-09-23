# 8. Stages merged or dropped


You asked for this explicitly, and there is precedent: `embed-naflex`,
`notpix` and `caption-joycaption` were each retired into something else in the
last fortnight and the pipeline got simpler and faster each time.

**Decided by the owner, 2026-09-18, on the two measurements below.** 17 live
stages become 15.

* **`frames` folds into `features.extract`.** `groups.frames` is
  `getattr(im, "n_frames", 1)` on an image `extract` already holds open
  (`pad/features.py:136`), so the whole stage is one line inside a decode that
  is already paid: **+0.49ms on a GIF, and nothing measurable on PNG or WebP**
  (|difference| < 0.1ms over 300 files of each, `probes/frames_in_extract.py`).
  GIF is 5.6% of the corpus, so corpus-wide this is **0.027 ms an image at
  ingest** — against a stage whose *ordering* SELECT alone is ~6.5s a call,
  which is why its chunk multiplier had to be 128. The stage, its runner, its
  multiplier and its scan all go; `n_frames` becomes NOT NULL from birth and is
  a core column in § 2 rather than a nullable one. The cost lands on the
  scraper's worker threads, where `extract` already runs: ~5s a minute at the
  measured 10k/min arrival rate, spread over the pool.

* **`stats` and `pixels` become one `measure` stage.** Both open
  `COALESCE(clean_path, path)` and both write columns of the *same* `stats`
  row; `outliers.measure` wants `fit()`+RGBA and `pixels._job` wants RGB capped
  at 1200 and 512, which one open serves — `fit`'s in-place `thumbnail` simply
  runs second. The decode is **16.30ms paid twice against 10.47ms paid once,
  1.56x** (`probes/stats_pixels_decode.py`, n=400 uniform live images), and the
  decode is 21% of the pair, so the merge is **1.08x on the combined stage**
  (78.99 ms/img single-threaded, ~73.1 derived) plus one of the two pending
  scans (3.8s + 3.5s, § 14dw). At 6.6M rows that is roughly 2.9h of CPU lane a
  full pass. This is the `dither`+`aa` merge one level up, and it takes the same
  shape: **one** pending predicate — "missing any column of `image_stats`" —
  written once and read by both the scheduler and the runner. The cost of that
  single predicate is that adding a stats column re-pends the decode for
  `dither`/`aa` too; that decode is one the column addition was paying anyway.

* **The paused facet half of `attrs` is deleted.** `FIELDS_FULL`, the
  `--facets` flag and the ten facet columns go. It has not written a column
  since § 12d and had answered **1,991 rows of 6,716,808** — 0.03%. Those 1,991
  are not dropped on the floor: the ETL carries them into `image_facts` as
  19,910 rows with `source='attrs'`, which costs nothing because § 3 is building
  that table regardless, and reviving the half later is then a write to an
  existing table instead of a migration. The code is recoverable from git if it
  is ever wanted back.

* **`embed-text`'s pending set** (`captions` GROUP BY anti-join) is one of the
  scan class this whole document is about; § 5 makes it a predicate. No stage
  change, and no separate decision — it falls out of the design already agreed.

**Rejected: merging `arrival` and `suspects`.** Their pending sets differ by
exactly one clause — `suspects` also requires a `stats` row — so merging gates
the stage that *retires proved copies* behind the measure lane. `arrival` had
770,792 rows pending against `stats`' 2,492,691 on 2026-09-18. The saving would
have been two scans of 5.8s and 7.9s, which § 5's partial indexes take to ~0
anyway. Declined by the owner on that reading.

Not touched: `clean`, `sign`, `embed-image`, `split`, `medium`, both
captioners, `align`, `artist-focus`, `neighbours`, `attrs`' caption half. Each
has a documented reason to exist in its own place in `STAGES`.
