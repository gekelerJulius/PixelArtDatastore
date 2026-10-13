# § 14hm. 3.05% [0.0259, 0.0356] of the gated corpus sits inside one published palette at tolerance 12 (2026-10-09)

TODO entry 58. The kill-gate: on 4,990 uniform gated rows (`state = 'live' AND
{pg.gate_sql()}` and `id % 1703 = 7` — one residue class, because the store is
loaded in source order and a contiguous block is one artist's upload), the share
with >= 90% of its solid colours inside one of 13 published palettes (390
colours, Lospec's list, now `pad/palettes.py`). **152 of 4,990 = 3.05%
[0.0259, 0.0356]**, over the entry's ~2% cut, so the entry is wired and not
closed.

**The tolerance is the whole claim, and the sweep is its bound.** RGB
Euclidean distance, 0-255: **6** (clean's `MIN_MERGE`, a quality-95 JPEG) →
1.14% [0.0087, 0.0148]; **12** → 3.05%; **24** → 38.16% [0.3681, 0.3952];
**48** (clean's `MAX_MERGE`, a heavily compressed one) → 99.06%
[0.9875, 0.9931]. A rate at 24 is not a palette finding: the two 64-colour
palettes cover 15.5% and 16.7% of the colour cube at that tolerance and match
18.9% and 31.0% of the rows, so the number is the coverage. 12 sits at the q95
end, where the cleaned half of the corpus is, and is the shipped `palette.TOL`.

Per palette at 12 — rows matched, and the share of the cube that palette covers
at that tolerance, which is the ceiling the rate means nothing above:
endesga-64 62 = 1.242% [0.0095, 0.0159] (covers 2.3%), aap-64 57 = 1.142%
(2.5%), nes 40 = 0.802% (1.5%), zx-spectrum 29 = 0.581% (0.2%), db32 28 =
0.561% (1.3%), 2x2x2 27 = 0.541% (0.1%), fourbit 20 = 0.401% (0.4%), pico-8 9 =
0.180% (0.5%), resurrect-64 6, endesga-32 5, db16 0, and **gameboy 0,
gameboy-pocket 0** — the two fixed hardware screens, at 4 and 12 colours, match
nothing at any tolerance below 48.

By colour count, the band that makes the headline honest: 1-2 colours 17/24 =
70.83% [0.4891, 0.8738] (a 2-colour image fits any palette containing black),
3-4 24/216 = 11.11% [0.0725, 0.1608], 5-8 11/802 = 1.37% [0.0069, 0.0244],
**9-16 92/3,142 = 2.93% [0.0237, 0.0358]**, 17-32 8/806 = 0.99%
[0.0043, 0.0195]. Two thirds of the matches are the 9-16 band, where a palette
match says something; the 1-2 band is 24 rows and trivial.

**Rate**: 4,990 rows in 3.08s = **1,622 rows/s on one core**, so the corpus's
7.9M live images is **1.4 h** of CPU on cores 8-19, no card.

The rules the shipped code carries, each one a measured thing:

* **Alpha is in the denominator, and alpha 0 is not a colour.** A
  semi-transparent pixel counts against the match (an anti-aliased edge sinks
  it); a fully transparent one is dropped. `clean` quantizes alpha to binary on
  the lossy path, so a partial alpha is exactly the damage the tolerance exists
  for.
* **`true_palette` only when `true_colors <= 32`.** `features.true_palette` is
  `np.unique` truncated at 32, so past 32 colours it is the 32 darkest colours
  in the file, not the colours the art is made of. Past that the pass uses the
  stored `palette`.
* **The pass stamps, not an anti-join.** It writes one `pg.FACT` row
  (`attr = source = 'palette'`, `conf` = the share) per match and
  `images.palette_at` for **every row it scans** (alembic 0015). Three quarters
  of the gated corpus can never clear the bar, so a `NOT EXISTS` over
  `image_facts` would re-scan those rows on every run, forever.

**Not run** (it had been, and has been again: § 14ir): 1.4 h of CPU, and the stamp is an UPDATE over 7.9M rows — the
more-than-a-handful class.

Script: `probes/palette_match.py` (read-only, no writes; the tolerance sweep and
the coverage column are its guard against a rate that is only coverage).
Shipped: `pad/palettes.py`, `pad/palette.py`, `pad palette`, the `?palette=`
filter and chip in browse, `tests/test_palette.py`.
