## 14fm. Snow spares a drawing on static and a picture under grain

*2026-09-29, `probes/snow_spare.py` (the measure and `--deal`), `pad snow
--rescore`, `tests/test_snow.py`. Entry 97.*

§ 14et's rule caught 7 real images in the ~130 of its flags that were read:
four figures drawn on static and three illustrations under grain. The
canvases start at a share of 0.60 and the art sits above that, so no cut on
the share separates them. Two measures do, both read off the tile grid that
`snow.grid` already builds. The grid is now sampled with a 2D stride, so tiles
that are neighbours in the grid are neighbours in the picture.

* **Region.** The largest 4-connected region of opaque, non-noise tiles
  (`scipy.ndimage.label`). A figure is one big region. A chain canvas's banner
  is a strip and its dots are specks. Transparent tiles are excluded, because
  counted as a region they spared every canvas with a transparent margin.
* **Spread.** The per-channel sd of the noise tiles' mean colours. Uniform
  static averages to one colour in every tile: one tile is 256 draws of sd
  ~74, so the sd of the means is ~5. Grain over a picture keeps the picture in
  its tile means.

Over the 14,786 rows ever flagged, in any state (the v4 gate had retired
3,028 of the live flags), 14,779 of which are not the art:

| | big region (share of frame) | spread |
|---|---|---|
| not art, p50 / p90 / p99 | 0.091 / 0.333 / 0.333 | 5.25 / 5.96 / 21.5 |
| grain art: 487193 / 541118 / 8384957 | | 40.7 / 28.0 / 29.7 |
| figures: 11371540, 11371623 / 13238628 / 12365137 | 0.396 / 0.38 / 0.38 | |

The figures' regions span 0.83-0.97 of the height and 0.65-0.81 of the width.
`spared` = spread >= 10, **or** a region >= 25% of the frame that spans >= 60%
of both height and width. A spared image scores `min(share, CUT / 2)`, so it
reads as the ambiguous band and stays with a person.

**It spares all 7, and 513 of the other 14,770 flags (3.5%)**, under the
entry's 10% limit on lost canvas hits. On contact sheets the 513 are mostly
the same two kinds: drawings on static and art under grain, plus a few doodle
canvases and mosaics. So the 3.5% is mostly the rule's own error, not
leakage.

**Applied.** `pad snow --rescore` re-measured the 14,797 rows that were
flagged or were `snow:` rejects, and restored **422** rejects together with
their retired byte copies. Spared rows that another rule had retired (the v4
gate: 63) keep that rule's verdict. One reject whose file no longer decodes
(-1) stays retired. What is left flagged: 11,218 `snow:` rejects, 75 live
rows, and 2,961 rows the gate retired. `pad snow --apply` is still not run.

**The read that gates `--apply`.** 200 of what is still flagged, uniform over
the live rows and the `snow:` rejects no card has touched (`snow_spare.py
--deal`, seed 97), are on `/label?q=readgate` as `snow:still:<state>`. The
md5 order drew all 200 from the rejects, since the 75 live rows are 0.7% of
the pool. The bar is at most 1% art: two art cards fail it. On 200 cards, zero
art bounds the rate at 1.8% (Clopper-Pearson 95% upper bound), so the read can fail the rule
but cannot certify it below 1%. That takes 370 art-free cards.

**The read (2026-09-29, `probes/snow_spare.py --read`).** All 200 answered:
195 scored 1, 3 scored 2 and 2 scored 3, and **none scored 4-5 (upper bound
1.8%)**. Read as "art" = anything above a 1, **5/200 fails the bar**. Read
under the owner's five-score acceptance for a retiring rule (retire most 1-2,
some 3, almost no 4-5), it passes. Four of the five are live now, restored by
their own answers; the fifth is a duplicate reject. Four of them have a
*compact* non-noise region (both bbox sides >= 3 tiles) that `spared`'s 25%
and 60% thresholds miss. Sparing on that as well would catch 4/4 of the live
ones but also **30/195 (15%) of the 1s**, over the entry's 10% cost limit, so
it is not adopted. `--apply` (75 live rows) waits on which reading of the
bar the owner takes.
