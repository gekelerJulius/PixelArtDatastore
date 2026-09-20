# § 14az. The v3 `edges` key made the vectors work and killed the split that motivated it (2026-09-08)


The worklist served the 182 `edges@v2` re-asks and 176 came back, so the key is
**287 answers, 251 usable**: 105 `soft shading only`, 74 `hard pixels`, 72
`anti-aliased`, 36 `unclear`. Two things it settles run opposite ways.

**§ 14ar's split does not exist.** The v3 card was written so `iso` (blend runs
of 1-2 px, a boundary) would own `anti-aliased` and `ramp` (long runs, an
interior) would own `soft shading only`. Neither does, one-vs-rest over 251:

| class | `iso` | `ramp` | `stats.aa` (their union) |
|---|---|---|---|
| `anti-aliased` | 0.732 [0.664, 0.791] | 0.750 [0.685, 0.808] | **0.797 [0.737, 0.856]** |
| `soft shading only` | 0.514 [0.437, 0.587] | 0.615 [0.547, 0.683] | 0.562 [0.489, 0.633] |
| `hard pixels` | 0.256 [0.190, 0.325] | 0.120 [0.079, 0.165] | 0.135 [0.084, 0.190] |

`ramp` scores `anti-aliased` at least as well as `iso` does, and the union beats
both. Nothing scores the class the split was invented for: `soft shading only`
is 0.615 at best and `iso` is exactly chance on it. **The eye and the detector
are not on the same quantity after all** — a person calls a long tonal run
"shading" and a short one "anti-aliasing", and `iso`/`ramp` measure run length
and agree with neither. No `iso` or `ramp` column should be added
(`probes/edges_v3.py`).

**And the negative tail shipped under a name it no longer owns.** § 14ap's
`aa <= 0.0033 -> hard pixels` was 0.957 [0.781, 0.999] on the two-value key.
On the v3 key, same cut, same corpus:

| statement at `aa <= 0.0033` (n=42, cov 0.17) | precision |
|---|---|
| `hard pixels` | 0.786 [0.645, 0.888] |
| **not `anti-aliased`** | **0.976 [0.894, 0.997]** |

Eight of the nine misses are `soft shading only`. The tail was never evidence
about the interior — zero blend pixels proves no edge blend and says nothing
about a gradient — and under a two-value question those were the same sentence.
A threshold that ships as a class name inherits every later change to what the
name means; this one has to ship as `edges != anti-aliased` or be re-fitted.

**The vectors are not below chance any more; the old question was.** Entry 30
recorded `edges` as below chance on all four backbones. Three-class,
out-of-fold, grouped by variant family, over the same 251 rows:

| features | accuracy | McNemar vs majority |
|---|---|---|
| majority (`soft shading only`) | 0.418 | — |
| `iso`+`ramp`+`aa` | 0.586 [0.522, 0.647] | 97/55 p=0.001 |
| siglip2 | 0.657 [0.595, 0.716] | 95/35 p<0.001 |
| **siglip2, C picked on inner folds** (`facets._fit`) | **0.681 [0.620, 0.738]** | — |
| siglip2 + `image_tags` (90) | 0.713 [0.653, 0.768] | 104/30 p<0.001 |
| siglip2 + `iso`/`ramp`/`aa` | 0.665 [0.603, 0.723] | 97/35 p<0.001 |

Adding `iso`/`ramp`/`aa` to siglip2 is *below* siglip2 alone. The embedding was
never invariant to this: the v2 class was 61% a mixture of two phenomena
(§ 14ar), and a probe cannot fit a label that means two things. **Rewriting the
question was worth more than any model or feature tried on it** - the same
vectors, the same images, a different card.

**It still does not ship, and the tags are not the way in.** Precision at a
coverage on the corpus (`facets.probe edges --dry`, siglip2, 1,037,304 rows):

| cov | 0.20 | 0.25 | 0.30 | 0.40 | 0.50 | 0.60 | 1.00 |
|---|---|---|---|---|---|---|---|
| precision | 0.860 | 0.825 | 0.827 | **0.830** [0.742, 0.898] | 0.810 | 0.801 | 0.681 |

Flat from 0.20 to 0.60 - a plateau, not a peak, so no coverage is being missed -
and it sits *at* the 0.86 bar (§ 14ab) with the CI straddling it, where
`outline` shipped at 0.830 [0.702, 0.919]. What it answers is healthy, which is
the check `viewpoint` failed (§ 14ai): at cov 0.40 the corpus comes back
`soft shading only` 0.604, `hard pixels` 0.303, `anti-aliased` 0.094, three
live values rather than a constant.

The +0.03 from `image_tags` does not close that gap and could not be shipped if
it did. Split by whether the feature exists corpus-wide:

| features | accuracy | on how many images |
|---|---|---|
| `source` tags only (47) | 0.673 [0.611, 0.731] | 306,699 |
| attrs-derived only (43: `style`, `perspective`, `objects`…) | 0.510 [0.446, 0.573] | **5,062** |
| siglip2 + `source` only | 0.677 [0.616, 0.735] | — |

**Half the lift's features exist on 0.5% of the corpus**, because `image_tags`
is `source` plus qwen3-vl's `attrs` read of the same image, and every labelled
row has attrs by construction - the deck draws from families that have been
through it. Every accuracy in both tables overlaps every other; on the number
that decides shipping there is one candidate, siglip2, and it is 0.03 short.

**So the limit is the key again, exactly as § 14ae said for `outline`.** n=251
with a 12-point CI, and **77% of it is the re-asks**, drawn aa-high: the probe
scores 0.742 on those (majority 0.392) and 0.614 on the 57 § 14av rows
(majority 0.509). Neither half is unbiased - every row this deck writes is a
stratum row - but only one of them is enriched *on the axis being measured*,
and n=57 is not a number to ship on either way. What buys this column is fresh
§ 14av cards - not a model, a feature, or a second labeller (§ 14aw).
**Yardstick: precision at cov 0.40 with a CI whose lower bound clears 0.86.**
`probes/edges_v3.py` is the whole measurement and re-runs in three minutes.

**The next 400 are in `worklist.tsv`** (2026-09-08), taken from
`label_queue("attrs", "edges")` rather than from `stats.aa`, and the difference
is the point:

| | n | median `aa` | p75 | share `aa` > 0.1 | sources |
|---|---|---|---|---|---|
| the key so far | 287 | 0.3543 | 0.4051 | 0.54 | — |
| **the new deck** | 400 | 0.0163 | 0.0304 | **0.02** | 8 |
| corpus (3,072 hash sample) | 3,072 | 0.0141 | 0.0295 | 0.02 | — |

The old list was built aa-high to find the missing `anti-aliased` class and it
worked - 6 answers to 72. This one is drawn on the AXES deficit instead, so it
tracks the corpus on `aa` and spreads over `hf:opengameart` and `hf:lpc-4view`,
the two § 14au named as under-labelled. Expect a *slower* `anti-aliased` fill
rate than the last 182: that is the cost of a key whose precision at a coverage
means something about the corpus, and it is the number the column is short of.
