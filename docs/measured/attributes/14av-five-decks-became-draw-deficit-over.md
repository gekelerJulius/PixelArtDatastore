# § 14av. Five decks became one, and the draw is a deficit over five axes (2026-09-07)


§ 14aq balanced `dither`'s deck across log score bins; § 14au showed the *other*
deck was round-robin over `source` and had spent 87% of the corpus's entitlement
on 13% of it. Those are the same problem twice, and `label_queue` was carrying
five answers to it: the § 2c hash draw, the same draw narrowed to one attribute
(`?q=viewpoint`, `?q=outline`), and two score-first sub-decks. All four facets
now come off one query.

**The rule.** A row sits in one cell per axis. The cell's *entitlement* is its
quota share of the deck; its *spend* is the answers already in it plus this
deck's own running count in it (`+ row_number()`, for the reason § 14aq gives -
on the stored count alone every empty cell ties and the hash then serves them in
proportion to cell size, which is the unbiased draw with extra steps). Need is
`sum over axes of spend / entitlement`, smallest first.

**Two quota rules, because the axes answer different questions.** Provenance
axes - `source`, palette size - get **sqrt of the candidate count**: opengameart
stays ahead of r/blender without taking 40% of every deck, which is what a
corpus prevalence needs and what round-robin got wrong by a factor of six on
`outline`. Score and probe axes - `stats.dither`, `stats.aa`, the stored
`outline` probe's confidence - get a **flat** quota: those cells exist to resolve
P(answer | score), and a bin holding a million rows is no more informative there
than one holding four hundred.

**Three things had to be right or the draw silently degenerates.**

* **A NULL cell is not a free ride.** With `CASE WHEN score > 0 THEN bin END`,
  a row the detector scored zero contributes no term at all and is therefore
  cheapest: 214 of the first 400 cards came back scoreless. Every expression
  names a cell for every row (`ditherz`, `p?`).
* **`MATERIALIZED` is load-bearing.** `cand` is referenced sixteen times and
  sqlite re-ran the whole candidate scan per reference: **3.8s against minutes**.
* **The hash prefilter is free.** The draw serves 400 rows and orders by that
  hash inside a cell anyway, so restricting to a fifth of the corpus costs
  nothing and takes five window sorts from 19s to 3.8s. It is also the one thing
  a three-row test store trips over, which is what `tests/test_label.py`'s ids
  are chosen around.

400 cards, current corpus: `source` r/PixelArt 170 / lpc 130 / opengameart 65 /
r/IndieDev 14 (sqrt over *candidates*, which is not the corpus - lpc's members
inherit and most of opengameart is already answered); palette 7 buckets over 10;
`dither` bins 36/26/23/31/58/56/47/37 across bins 0-7 with 47 in the zero cell;
`aa` bins peaking 73/67 where the corpus is; probe confidence 123/123/26/6 plus
122 with no probe row.

**Every label this deck writes is a stratum row, and there is no unstratified
deck left to pool with.** That is the deliberate trade: all five axes are stored
columns, so the stratum is exactly reconstructible and any corpus number is the
per-cell rate reweighted by the corpus histogram - which § 14at showed is
*tighter* than the unstratified draw, not looser. What it costs is that a pooled
count off `attributes` is now always wrong, where before it was only wrong for
the two score-first decks.

Retired with it: `?q=viewpoint`, `?q=outline`, `?q=dither`, `?q=edges` and the
`SCORED` map. `mode_of()` folds an unrecognised `?q=` onto the subject deck -
`?q=dither` stayed a live url after its branch went and served a differently
drawn queue under the old name.
