# § 14ea. Cutting sheets costs 25 days and 1.43M rows; a GIF's keyframes are a sheet we do not have, and the threshold that picks them barely matters (2026-09-20)


Three questions asked together, because they are one decision: what a sprite
sheet should be in this corpus. The corpus is **8,012,543 live and 1,842,691
retired** as this is written, against the 689,529 of § 14dc six days earlier -
so every share below is on a corpus twelve times the one the cutting rules were
written for.

**What cutting costs.** `split` has **4,902,856 rows pending at 137 rows/min -
25 days of the vec lane**, the most expensive pending set in the pipeline. What
it has bought is **1,428,930 cell rows**, 17.8% of the live corpus, each of
which then pays a `clean`, an `embed-image`, two captioners, an `align` and an
`attrs` of its own. The parent is kept by design (`groups.run`: "sixteen
character portraits in a grid" is a true caption for it), so every one of those
cells is a fragment of an image the corpus already holds - and the
over-weighting that creates is the same sampling problem a recolour causes,
without the recolour's second answer to the colour question.

The owner's call (2026-09-20): **leave sheets whole**. The grid is still
detected and recorded, so nothing downstream loses the ability to cut on
demand; the related parts of a sheet are grouped by construction rather than by
a `groups` row; and a generative model trained on this corpus can learn the
sheet as a form, which it cannot learn from cells. `groups.verdict` is already
the half of the stage that decides without writing.

**What the cells' bytes are worth, and what a purge is worth on today's
corpus.** `pad purge` dry run: of 1,842,691 retired rows only **374,417 still
have a file at all - 42.2 GB** (deterministic tier) plus 0.6 GB (review tier);
the rest are zip members or were purged in § 14ds. Derived files behind non-live
rows are **1,952 files, 0.1 GB**: already clean. So on this corpus purging is
worth ~43 GB, not the 174 GB of § 14ds, and the disk (3.0 TB of 3.6 TB used,
`data/` 1.9 TB, `derived/` 155 GB, `sheets/` 2.9 GB) is live originals. The
cells' own files are `sheets/` 2.9 GB plus their share of `derived/`.

**GIFs: 459,069 live animated files, 18,977,937 frames, and every stage reads
frame 0** (§ 14dv priced what that costs the index). Median 11 frames, max
54,028. A keyframe here is a frame differing from the *last kept* frame on at
least `MIN_CHANGE` of its pixels - one test, which collapses exact repeats as
its zero case. `probes/gif_keyframes.py` on 200 uniform live animated rows,
three thresholds each (492s, 2.46s a gif for all three):

| `MIN_CHANGE` | p50 | p75 | p90 | >= 4 keyframes | capped at 32 | cells/gif |
|---|---|---|---|---|---|---|
| 0.005 | 9 | 36 | 91 | 80.5% | 27.0% | 18.0 |
| 0.01  | 9 | 30 | 85 | 77.5% | 24.0% | 17.6 |
| 0.02  | 8 | 25 | 81 | 73.0% | 21.5% | 17.1 |

**The threshold is not where the value is, and that is a bound, not a
shrug**: over a fourfold range the montage moves by **<= 0.9 cells (5%)** and
the share of GIFs that become sheets at all by **<= 7.5 points**. The cap
decides far more - 24% of GIFs hit 32 cells, and at p90 = 85 keyframes a capped
montage summarises rather than represents. `MIN_CHANGE = 0.01` is taken as the
middle of a range whose ends do not differ meaningfully, and is not tuned
further. Floor 4 and cap 32 are the owner's (2026-09-20).

Two things the montages showed that the percentiles did not. Coalescing is
right - each cell is a full canvas, not a disposal patch, which was the one
failure that would have produced 355k montages of transparent scraps quietly.
And **a screen recording eats a whole montage**: id 3302367 is 172 frames of
gameplay, 29 of them keyframes at 0.02, all near-identical. That needs no new
detector - `medium` scores "is this pixel art" and the suspects tier gates the
captioners, so a recording's montage inherits the skip its still already has.

An earlier run of the same probe at cap 16 put 32.0% of GIFs over the cap and
1,796 cells across 163 of 200 GIFs; the cap was raised to 32 on that number.

At 77.5% of 459,069 GIFs and ~17.6 cells each, this is **~356,000 new sheets**
for ~12 h across the CPU pool (684 ms a GIF single-core at one threshold, 87 h
of one core) plus ~2 h of card to re-embed what re-cleans. The captions of
those rows describe frame 0 and have to be retired with the pass
(`pad retire-captions`), which `clean`'s rewrite branch does *not* do for
itself - it drops the vector, the stats, the align rows and the hashes, and
leaves the captions where they are.

**Done, and the rate went up rather than down** (2026-09-20). `groups.split`,
`unsplit` and the `sheet` group kind are deleted; `groups.record_grid` writes
`images.sheet` = cells detected and `image_side.meta.grid = {rows, cols, cw,
ch}`. `probes/split_rate.py` over 2,000 live embedded rows: **32.8 rows/s**
against the 23.2 the cutting stage ran at (pipeline.py `_split`), and **0 rows
inserted into `images`** - the two halves of entry 74's yardstick. The 4.2 s
ordering select is now the stage's own cost, so the chunk size there is worth
re-measuring before it is trusted again. A redo over 50 rows still holding
`sheet > 0` returned all 50 as sheets with their grids written, which is the
check that the detector itself did not move.

**And the cells are out** (2026-09-20). `pad split --uncut` (`groups.uncut`,
one UPDATE per 20k rows) retired 347,864 live cells; the rest of the 1,429,111
rows carrying `meta.sheet_of` were already non-live from the cut-era unsplits.
Live 8,012,344 -> 7,666,237, and no live row carries `sheet_of` any more.
`pad variants --group` afterwards, because a retired cell may have been its
family's elected `groups.rep`: copy 79,834 groups / 274,532 images, variant
57,530 / 245,330 - with 3,059,575 images still unsigned behind the `sign`
backlog, so that election is provisional and the command is worth re-running.
The bytes are still on disk: `pad purge --tier deterministic --apply` is the
only irreversible step in the sequence and has not been run.

**And the bytes are gone.** `pad purge --tier deterministic --apply`
(2026-09-20) unlinked **722,959 files, 41.5 GB** - the cell files the cutting
era wrote plus every other deterministic reject that still had one. Checked
before it ran, because this is the one step here that no row flip inverts: of
the 1,445,485 deterministic reject paths, **0** are also a live row's `path`
and **0** are a live row's `clean_path`. The rows, their `meta.url` and their
vectors are untouched; what was unlinked is re-fetchable and nothing else is.

**The montage is in `clean`, at 25 cells.** `clean.keyframes` /
`clean.montage` run inside `restore()`, so a GIF is cleaned into its own
keyframe sheet in the pass that was already going to open it: `MIN_CHANGE
= 0.01` against the last kept frame, under 4 keyframes it stays the still it
is today, over **25** (the owner, 2026-09-20, down from the probe's 32) the
cells are sampled evenly with first and last always in, and `MAX_READ = 400`
plus a `features.MAX_PIXELS` budget are the two ceilings the `RLIMIT_AS`
workers need. `run()` writes `sheet` and `meta.grid` with it, the way
`groups.record_grid` would, so `split` never re-examines a montage. Measured
over 120 random live GIFs through the real `restore()`: **79.2% become a
montage** (the probe's keyframe-only figure was 77.5%), **13.9 cells** each,
**29.5% capped** at 25, 0 errors, **1.80 s/GIF** on one core - 459k GIFs is
~19 h across the pool, against the 684 ms the probe measured for keyframe
selection alone.
