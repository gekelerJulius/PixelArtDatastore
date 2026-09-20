# § 14cr. The combined rule holds at n=803, its margin over the vector alone does not, and the deck was spending half its cards where nothing was in doubt


Two more decks were labelled (v17 answered out, and the round before it), taking
the unbiased stratum from 754 to **803** and the training side to 6,361. Same
probe, same form, one larger sample.

| instrument | width | held-out AUC | C |
|---|---|---|---|
| 22 scalars + cos | 22 | 0.9217 | 1.0 |
| 1152-d embedding | 1,152 | 0.9433 | 0.001 |
| both, concatenated | 1,174 | **0.9443** | 0.001 |

| difference | point | 95% CI | |
|---|---|---|---|
| embedding − scalars | **+0.0216** | [+0.0074, +0.0360] | excludes zero |
| both − scalars | **+0.0227** | [+0.0088, +0.0365] | excludes zero |
| both − embedding | +0.0010 | [−0.0000, +0.0020] | **straddles zero, MDE ±0.0020** |

**1. § 14cq's finding 2 does not survive the larger sample.** It read +0.0011
[+0.0001, +0.0021] at n=754 and concluded the scalars are "not redundant". At
n=803 the point estimate is unmoved (+0.0010) and the interval straddles zero:
that bound was sitting on zero all along and which side it fell was resample
luck. The honest statement is that **this margin is not resolvable at this n** -
neither "the scalars add something" nor "the scalars are redundant" is supported.
§ 14cq's other findings stand; only that one is withdrawn.

The design does not change, for reasons that do not depend on the margin: the
concatenation is **>= the embedding alone at every leakage cut** (0.9443, 0.9470,
0.9443, 0.9220 below), the scalars are already computed and already in every
snapshot, and § 14cn measured `opaque_area` at 2.15x the fire set independently
of this probe. Keeping both costs 22 columns.

**2. The leakage check repeats.** Nearest training-card cosine over the held-out
set is p50 0.9389, max 1.0004 (float32 rounding on an exact duplicate):

| cut | n | 22 scalars | embedding | both |
|---|---|---|---|---|
| none | 803 | 0.9217 | 0.9433 | 0.9443 |
| < 0.99 | 782 | 0.9243 | 0.9458 | 0.9470 |
| < 0.98 | 725 | 0.9234 | 0.9430 | 0.9443 |
| < 0.95 | 483 | **0.8768** | 0.9191 | 0.9220 |

Same shape as § 14cq: cutting near-duplicates costs the scalars 0.045 and the
vector 0.024, so leakage was flattering the hand features, not the embedding.

**3. Half the deck's cards were going where the answer was never in doubt.** The
uniform stratum is the corpus in miniature, so a decile of it is a decile of the
corpus - the crossover can be located without scoring a single unlabelled image:

| band | corpus rank | min p | n | reject rate |
|---|---|---|---|---|
| 0-10% | 140,227 | 0.979 | 80 | 97.5% |
| 10-20% | 280,454 | 0.948 | 80 | 90.0% |
| 20-30% | 420,681 | 0.891 | 80 | 88.8% |
| 30-40% | 560,908 | 0.760 | 81 | 85.2% |
| **40-50%** | **701,136** | 0.389 | 80 | **56.2%** |
| **50-60%** | **841,363** | 0.153 | 80 | **12.5%** |
| 60-70% | 981,590 | 0.064 | 81 | 3.7% |
| 70-100% | 1,402,272 | 0.003 | 241 | 2.1% |

The answer is in doubt between corpus rank **560,000 and 840,000** and nowhere
else. `RANK_BINS` was cutting five of its seven bins above rank 100,000, and
every one of them came back 40/40 reject at v9 through v17 - 200 cards a round,
zero information, and precisely the "known likely rejects" a person does not need
to be shown again. Re-cut to `(0, 100_000, 300_000, 500_000, 700_000, 900_000,
None)`: one control bin at the top, the rest spanning the crossover. This changes
`tally`'s pooling keys, so the old bins stop accumulating and the new ones start
at n=0 - correct, since a bin is a question and these are different questions,
but the tally table will look like it regressed for a few rounds.

**4. 803 uniform cards cannot certify a cut, at any depth, and this is not a
close call.** The exact two-sided bound `tally` uses, over the same cards:

| top | cards | reject | precision | exact lb | corpus fires |
|---|---|---|---|---|---|
| 1% | 8 | 8 | 100.0% | 0.6306 | 14,022 |
| 5% | 40 | 40 | 100.0% | 0.9119 | 70,113 |
| 6% | 48 | 48 | 100.0% | **0.9260** | 84,136 |
| 10% | 80 | 78 | 97.5% | 0.9126 | 140,227 |
| 20% | 161 | 151 | 93.8% | 0.8887 | 280,454 |

Nothing reaches BAR = 0.95. Not because the ranking is weak - the top 5% is 40
for 40 - but because a uniform sample puts only 8 cards in the top 1%, and a
bound over 8 cards is wide however clean they are. So the two strata keep their
separate jobs: **the uniform stratum sizes the ranking, the fire-set draw
certifies the cut** (entry 43's `v<N>:top`), and the bigger uniform sample is not
a reason to collapse them.

**5. Recorded before the round runs, as a prediction.** Point-estimate precision
is 100% to the top 5% = **70,113 images**, against v17's fire set of 5,000. If
the combined rule's `v18:top` certifies at a materially deeper cut, that is the
yardstick in entry 45 met; if it does not, this prediction was wrong and says so.
§ 14cp made its n≈700 call the same way and was right.

**6. Coverage, and one number that bounds it.** 54 live images of 1,402,272 have
no `emb_image` row, so a vector rule can never fire on them: 0.004%, which is not
a constraint. They score -1 and are skipped rather than imputed.

The wiring: `fit` concatenates 22 scalars then 1,152 components and freezes
`vdim`; `score` slices on `len(names)` to find the seam; `score_all` folds the
scaler into the weights (`_linear`) so the corpus pass is one matvec per 20,000
rows and never materialises 1.4M x 1152 float32, which would be 6.4 GB;
`fire_mask` is the one place that knows a vector rule cannot be evaluated in a
single call, for `certify` and `_eligible` alike. A card's vector is fetched by
id from `emb_image`/`emb_retired`, never from its snapshot, because no snapshot
ever carried one. All 17 frozen scalar rules replay **bit-for-bit identical**
under the new slicing, asserted rather than assumed (`tests/test_suspects_vector.py`),
because those models decide what `retire_fires` acts on.

**7. The corpus pass is a query-shape problem, not a matmul.** v18's first run
scored 1,339,512 images at **862 rows/s - 34 minutes**, which is absurd for what
is one matvec per row. Measured on 20,000 live ids:

| fetch | time | rate |
|---|---|---|
| `vectors()`, `IN (...)` chunks, both tables | 23.20s | 862 rows/s |
| `IN (...)` chunks, `emb_image` only | 23.19s | 862 rows/s |
| range scan, the `dupes.vectors` form | **1.07s** | **18,620 rows/s** |

**21.6x, and none of it is the second table** - `emb_retired` costs 0.01s of
23.20s, so the guess that it was half the cost was wrong. It is entirely the
`IN (...)` form against a vec0 table, the same shape CLAUDE.md records at 0.57s
against 10.0s.

**But it is a property of the *ids*, not of the query**, and the first two
attempts at this fix both got the condition wrong. Those 20,000 ids were
consecutive. On 5,000 ids drawn with `ORDER BY random()` the range scan is
**39.1s against the IN form's 7.1s - 5.5x the wrong way**, because a scattered
`BETWEEN lo AND hi` spans the whole table and reads 1.4M rows to keep 5,000. So
a guard went in at `span < 4n` - and gave most of the win away, because corpus
chunks are not as dense as assumed. Live ids run to 3,106,442 for 1,402,218
images, and the early range is heavily retired:

| chunk of 20,000 sorted ids | span | range scan | `IN (...)` | |
|---|---|---|---|---|
| at 0 | 109,497 | 1.10s | 22.93s | **20.9x** |
| at 400,000 | 23,352 | 1.05s | 23.64s | **22.4x** |
| at 1,000,000 | 27,286 | 1.04s | 24.73s | **23.8x** |

The scan reads the span at ~100,000 rows/s; the IN form manages ~870 ids/s. So
the scan wins until the span is ~115x the chunk, and a `4n` cutoff was rejecting
chunk@0 at 109,497 while it was still 20.9x faster. The guard is now `span <
40n`, measured rather than guessed, and it still sends the scattered caller
(620x) to the IN form. v18 itself paid the full 34 minutes. Re-timed end to end
after the fix: **124.1s for 1,339,512 rows = 10,790 rows/s**, so the pass is two
minutes rather than 34. That is below the 18,620 rows/s fetch rate because the
pass also does the matvec and discards what the scan over-reads, which is the
right trade at 12.5x.

**8. The frozen threshold is not saturated, though it prints as if it were.**
v18 froze at `t = 0.9999999999637941`, which a `:.6f` print renders `1.000000` -
and a rule of `s >= 1.0` would be one that cannot order the set it fires on.
It is not that: only **310** of 1,339,512 rows reach exactly 1.0, ranks 5,000 and
5,001 differ in the 13th decimal (…637941 against …637801), and recomputing the
whole corpus after the round reproduces `s >= t` as exactly **5,000** images,
`fresh` included. The vector model is far sharper than the scalar one - 70,784
rows above 0.999999 - so the scores bunch near 1 without tying. The margin at the
cut is ~1.4e-14, which is float64 noise away from a tie: worth knowing if a
frozen rule is ever replayed under a different BLAS, though `certify` and
`_eligible` recompute on the machine that froze it.

Nothing was retired for this. The bar stays entry 43's two looks at lb >= 0.95.
