# § 12. The tier rule works on two captioners, so entry 8 was not blocked (2026-09-03)


§ 2e measured agreement between captioners as a trust signal and got 0.544
against 0.226. It measured it on the eval set, which carries four to five
opinions per image. **The corpus carries two.** `florence2` and `wd-tagger` are
on all 694,682 rows; `dataset` on 78,414; `qwen3-vl` on 56,273 and rising with
entry 0; `joycaption` on 1,314. So the boundary § 2e implies - two corroborating
sources - is unreachable on 88.7% of the corpus, and entry 8 read that as
"waits on entry 0".

That was the wrong reading. Re-scored on the 806 scorable hand-labelled
subjects, **restricted to the captions the whole corpus actually has**, the
signal is not merely present, it is stronger per opinion:

| opinions available | tier 0 | tier 1 | tier 2 | tier >=3 |
|---|---|---|---|---|
| today (florence2, wd-tagger, dataset) | 0.244 (n=537) | 0.457 (n=234) | 0.886 (n=35) | — |
| + qwen3-vl (after entry 0) | 0.191 (n=277) | 0.449 (n=263) | 0.530 (n=234) | 0.906 (n=32) |
| everything on the eval set | 0.180 (n=189) | 0.327 (n=159) | 0.442 (n=208) | 0.584 (n=250) |

Read down a column and the tiers are the same measurement getting diluted:
with more opinions in the pool, "one of them agrees" is a weaker claim, so the
boundary moves right. With two captioners the split is at **>=1** and it
separates **0.244 from 0.513** (n=537 / 269). Adding a third moves it to >=2
and buys tier 0 an extra 0.05 of purity. Neither is worth waiting for the
other; the constant moves when the coverage does.

**Both confounds were asked, because § 5 exists.** Agreement could be "small
sprites are hard" or "opengameart is hopeless" wearing a hat, and it is
neither:

* *Within source*, on the twelve sources with >=5 labelled images in both
  cells, uncorroborated loses in ten: `pxart` 0.04 -> 0.43, `sprites-5class`
  0.16 -> 0.44, `reddit:PixelArt` 0.24 -> 0.50, `freepixel` 0.25 -> 0.52. The
  two inversions are `itch` (0.25 -> 0.09, n=11 above the line) and
  `reddit:AnimatedPixelArt` (0.35 -> 0.27, n=22).
* *Within drawn size* it is flat where it would have to vary: uncorroborated
  scores **0.24 / 0.25 / 0.25** below 32px, at 32-63px and at 64px and above.
  Size moves the corroborated cell (0.43 / 0.71 / 0.54) and not the
  uncorroborated one, which is the opposite of what a size confound looks like.

**What it costs corpus-wide.** Every image, top-ranked caption against the
rest, 15 seconds of CPU over 694,682 rows:

| tier | images | share |
|---|---|---|
| 0 | 381,068 | 54.9% |
| 1 | 235,102 | 33.8% |
| 2 | 77,447 | 11.1% |
| >=3 | 1,065 | 0.2% |

`hf:opengameart` is 100.0% uncorroborated and `hf:lpc-4view` is 10.5%, which is
the § 2c ranking arriving from a direction that never saw a label - the two
sources at the ends of that table are at the ends of this one. `reddit:PixelArt`
is 90.7% today and will fall as entry 0's pass lands, which is the visible part
of what that pass buys.

**Changed: nothing, in the end.** The abstention was written (`attrs.COMMIT`
above a `CORROBORATED` threshold, `attrs.ABSTAIN` below it, one
`bench.agreement` call on captions `prompt_for` already held in trust order),
committed, and reverted an hour later on § 12b, which measured the thing this
section had not: what `attrs` writes is not the top-ranked caption, it is the
merged one, and the merge behaves differently on exactly these rows.
