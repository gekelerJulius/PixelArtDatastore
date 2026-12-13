# 2b2. `frames` — how many pictures are actually in the file

**Retired as a stage 2026-09-19 (redesign § 8).** `n_frames` is one getattr in
`features.extract` now and NOT NULL on every row: +0.49ms on a GIF, 0.027ms an
image corpus-wide, against a stage whose ordering SELECT alone was ~6.5s a
call. What follows is the stage as it was, kept for why the column exists.

One container-header read per row into `images.n_frames`: 1 for a still, n for
an animation, and the read is from `path`, never `clean_path` - `clean` writes
one frame, so the cleaned file cannot answer this about itself.

The cheapest stage in the pipeline and the only one with no precondition at all.
Per format on 2,900 live files (`probes/frame_rate.py`): **PNG 0.17ms, JPEG
0.44, GIF 0.85, WebP 2.66** - so no format is skipped on the strength of
`images.format`, because an APNG is a PNG and 0.17ms is cheaper than being wrong
about which rows those are. With six threads the work is 0.06ms a row and the
stage is 74% its own pending query, which is why its chunk is 128x the
scheduler's: the `ORDER BY dupes.last` sorts the whole pending set through three
correlated subqueries before taking any of it, **~6.5s whatever the LIMIT**.
4.5M rows is ~19 minutes of the stage's own time - but the measure lane is
round-robin, so one chunk lands per rotation (~3 min observed beside `stats`,
`sign` and `pixels`) and the backlog drains over hours. That is the lane
working as intended: this stage has 4.5M rows pending and cheap-first would
otherwise hold the lane against three stages the captioners' GATE waits on.

Why a column at all: 5.6% of live rows are GIF and **48% of the corpus by byte**,
every stage indexes frame 0, and 53% of animated GIFs have a frame below 0.95
cosine from the one we indexed (docs/measured/bookkeeping.md § 14dv, TODO entry
66). Nothing could *name* those rows - `cmd_group` wrote an `animation` group
keyed on `group_id IS NULL`, a slot copy/variant grouping had already spent, and
had written 0 rows in the corpus's life. That half of `cmd_group` is deleted;
`n_frames > 1` is the test and it is an index seek.
