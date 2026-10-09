# § 14hl. The four geometry facts cost 1.007x the measure stage; the corpus pass is 6.9 h of CPU (2026-10-09)

TODO entry 57. `seam`, `tile_unit`, `bbox`, `fill` are now columns of
`image_stats` (alembic 0014: nullable, no default, no index, 0.46s with
`lock_timeout='5s'`), computed in `pad/geom.py` from the decoded native grid
and appended to `pixels.COLS`, so the stage's one upsert writes twenty columns.
`pg.PENDING` is untouched, so nothing re-pends.

**The rate, on the same 400 rows** — fixed ids, `md5(id::text)` order, warm
pass first, cores 8-19 with `PAD_DEVICE=cpu` and the card untouched, commit per
64, `pixels._job` + `pixels._SQL` called directly and never `pixels.run()`,
whose `flush()` calls `snow.retire`. Interleaved **row by row**: **37.61 ms/img
with geom, 37.34 ms/img without**, so geom costs **0.27 ms/img = 1.007x** the
stage, against 2.57 ms/img of decode. The first probe interleaved by *set* —
all 400 rows with geom, then all 400 without — and read 5.78 ms/img. The sign
of that difference flipped between runs (+5.78, then −9.61): the machine's
thermal drift, not the stage's cost. Row-by-row alternation is the shape that
cancels it, and geom alone is 0.26 ms/img.

**The price at 7.9M live rows**: 82.6 h single-process, **6.9 h on the 12
E-cores**, 5.9 h on the pipeline's 14-worker pool. The entry's "31h" was 5.03M
rows at 21.93 ms/img (4.2 h over 689,529); that rate at 7.9M is 48.1 h, so the
entry understated the rate ~1.95x and the corpus ~1.57x. The sample is a
uniform draw of live rows, so it carries the heavy tail the entry's 689k pass
did not: p50 25,088 px, p90 386,344 px, max 31.36M px.

**The re-decode changes no stored value on any old column.** dither, aa,
luma_range, noise **0/400 [0.0000, 0.0092]**; brightness, contrast, sat_mean,
sat_std, cast_rg, cast_yb, colorfulness, hue_conc, edge_density, entropy,
dom_share **1/400 [0.0001, 0.0138]**. `snow` differs on **139/400
[0.3009, 0.3964]** — all of them rows whose stored `snow` is NULL: 189/400
[0.4227, 0.5227] are NULL and 139 of those recomputed non-NULL, and **0/211
rows with a stored `snow` value differ [0.0000, 0.0173]**. 4,409,453 of
8,536,392 measured live rows have `snow` NULL, so the widening is a fill of a
known-NULL population, not a re-score.

**What the columns read on the 400**: `seam` 400/400 non-null, p50 0.0270,
min 0.0, max 0.4290; `tile_unit` **140/400 [0.3033, 0.3990]**, p50 32, min 8,
max 64; `bbox` 400/400; `fill` 400/400, p50 0.999925, min 0.0087, max 1.0.
`seam` masks the RGB by alpha, so a transparent edge is not a seam.

**The stage's last column is `snow` by position, and the four new columns took
it.** `pixels.py:125` and `clean.py:586` read `out[-1]` as the snow score, so
appending the geometry columns sent `fill` to `snow.retire`, which retires at
`>= 0.6` — and `fill` is 1.0 for every image with no alpha. Both sites now read
snow by name (`pixels.SNOW`), and `tests/test_pixels.py`'s
`test_an_opaque_image_survives_the_measure_stage` is the check: an opaque image
with `fill = 1.0` must stay live. `geom.of` also moved ahead of the `STATS_MAX`
resize, so the geometry is measured on the native grid, not the capped one.

Script: `probes/pixels_geometry.py` (warm pass, before/after rate on the fixed
400, per-column equality against the store, interleaved with/without geom, and
a check on a fresh 400-row sample it never writes). `tests/test_geom.py` is
offline arrays only.
