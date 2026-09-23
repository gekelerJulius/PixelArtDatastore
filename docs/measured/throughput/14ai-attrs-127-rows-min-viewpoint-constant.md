# § 14ai. `attrs` is 127 rows/min, `viewpoint` is a constant, and entry 8's cut is dead (2026-09-07)


Three questions that were all "waiting for the card back" and none of which
needed it. The pipeline was up throughout; every number here is CPU, SQL, or a
log file.

#### The caption-only prompt is 2.04x, and nobody had read the log

Entry 30 shipped `attrs.FIELDS_CAPTION` on 2026-09-06 and closed with "whether
that is also faster is **unmeasured** - it needs the card back". It did not: the
stage had been running the new prompt for eighty minutes and the chunk lines
answer it. 39 consecutive chunks, median gap **121s for 256 rows**:

| | calls/min | source |
|---|---|---|
| ten-field prompt, `-np 6` | 62.25 | § 14g |
| caption-only prompt, same config | **127** | 39 chunks, 2026-09-07 |

`nvidia-smi` alongside: **100% utilisation, 192.23W of a 200W cap, 11,159MiB of
12GB.** The card is saturated, so this is a ceiling and not a scheduler
artifact - the check CLAUDE.md requires before a rate is a measurement, and the
one that found § 14f's 45%/135W.

**The status page said 85/min and it was not wrong, it was averaged.** That
window had `artist-focus`, `embed-text` and `align` draining 194k-258k rows
each alongside `attrs`; once they hit zero the same counter reads 137/min. A
stage's rate taken while three others share its lane is the *scheduler's*
number, which is § 10c's lesson pointed the other way.

Corpus consequence: 628,222 pending is **3.44 days**, not the 5.4 every entry on
the file was quoting.

#### § 12c re-run: the tier split is unchanged, for a reason that is not stability

Entry 8 is priced on the share of the pending set where the merge is a no-op.
§ 12c measured 58.0% over 484,593 rows; entry 31 has since added 192,128 lpc
cells whose tier nobody had asked. 20 seconds of CPU:

| tier | rows | share |
|---|---|---|
| 0 - merge worth +0.111 [+0.065, +0.155] (§ 12b) | 265,246 | 42.2% |
| >=1 - merge worth +0.023 [-0.034, +0.079] | **362,976** | **57.8%** |

**57.8% against 58.0% is a coincidence and reading it as stability would be
wrong.** The composition moved hard underneath it: `hf:lpc-4view` is 192,513
rows at **21.3% tier >=1**, and `reddit:PixelArt` is 251,747 at **84.7%**. Two
large blocks pulling opposite ways landed on the old number.

At 127 rows/min the cut is **1.98 days of the 3.44**.

#### The probes: one ships, and the other is `medium` again

§ 14af closed by saying its thresholds were fitted on 92 images and "have to be
re-measured on the corpus's own confidence distribution before a pass writes
422k rows". Both of its conclusions changed when they were.

**The corpus is less confident than the key.** Mean confidence 0.710 over
1,037,369 rows; at 60% coverage the corpus threshold is 0.681 where the key said
0.704. A coverage transfers between the two distributions because it is a rank;
a threshold does not, and using the key's would have written a different set.

**`outline`, swept against those confidences:**

| cov | thr | precision on key | 95% CI | rows | answered classes |
|---|---|---|---|---|---|
| 1.00 | 0.500 | 0.764 | [0.662, 0.848] | 1,037,369 | 0.33 / 0.67 |
| 0.75 | 0.614 | 0.821 | [0.708, 0.904] | 778,027 | 0.28 / 0.72 |
| **0.60** | **0.681** | **0.830** | **[0.702, 0.919]** | **622,421** | 0.26 / 0.74 |
| 0.50 | 0.723 | 0.795 | [0.647, 0.902] | 518,685 | 0.24 / 0.76 |
| 0.25 | 0.803 | 0.727 | [0.498, 0.893] | 259,343 | 0.10 / 0.90 |

The maximum is at 0.60 and it falls away on both sides, so this is a peak and
not a corner of a plateau. **It is not § 14af's 0.891 at cov 0.50** - that came
back 0.795 here. The bar is 0.86 (§ 14ab), so `outline` sits *at* it within CI
rather than above it, and the CI is 22 points wide because the key is 89 rows.
Shipped anyway: 622,421 rows in `image_probes`, an absent row where it declines.

**`viewpoint` does not ship, and the reason is not its precision.** Its
precision does climb exactly as § 14af said - 0.662 at full coverage to 0.853 at
half. But the rows abstention keeps are not the confident ones, they are the
**flat** ones:

| cov | precision on key | answered classes on the corpus |
|---|---|---|
| 1.00 | 0.662 | flat 0.92, side view 0.02, three-quarter 0.06 |
| 0.75 | 0.765 | flat 0.99, three-quarter 0.01 |
| 0.60 | 0.829 | **flat 1.00** |
| 0.25 | 0.824 | **flat 1.00** |

At the operating point that makes it look shippable the column states one value
for every row it states anything about. **That is `medium`'s failure exactly**
(99.1% one value, § 12d) and a constant conditions nothing. § 14af could not see
it because it scored precision on 68 key rows and never asked what the corpus
was answered - the same shape as § 14u, where a scorer separated classes by
construction and the pooled number hid it.

So of the four SEEN attributes: `outline` ships marginally, `viewpoint` is a
constant, and `edges` and `dither` are below chance on every backbone (§ 14ad).
**One of four, not two.**

#### Entry 8's last blocker, and it kills the entry

Entry 8 was down to one unmeasured thing: `embed-text` embeds the `merged`
caption, so a skipped row carries a captioner's raw text into `emb_text`. Free
to ask, because `align` already stores cos(image, caption) per source - only
cos(image, merged) was missing, and that is one text forward through
`align.phrase` and `align.MODEL`, so the two cosines differ *only* in the text.

**Two runs were thrown away for the same bug in different clothes**, and it is
the § 12d/§ 14ah failure a third time. `ORDER BY i.id` returned 3,279 rows of
which **100% had `dataset` as their top caption**. Hash-ordered, the sample was
**79% `hf:lpc-4view`**. Both pooled to a confident wrong answer:

| sample | n | merged - top single | reading |
|---|---|---|---|
| by id (all `dataset`-topped) | 3,279 | **+0.0033** [+0.0024, +0.0043] | wrong population |
| hash-ordered (79% lpc) | 4,000 | **-0.0077** [-0.0089, -0.0064] | wrong population |
| `hf:lpc-4view` alone | 3,163 | -0.0135 | the merge *hurts* here |
| **`reddit:PixelArt` alone** | **83** | **+0.0146 [+0.0074, +0.0222]** | the cut's real population |

The pooled sign flips with the mix, and the two blocks pull opposite ways.
`reddit:PixelArt` is **213,253 of the 362,976 rows the cut would take (58.8%)**,
and there the merge *improves* the text vector by +0.0146, wilcoxon p=3e-04,
better on 68.7% of rows. Every non-lpc source agrees in sign: `opengameart`
+0.0300, `itch` +0.0254, `IndieDev` +0.0245, `freepixel` +0.0253.

**On § 14s's scale that is not small.** ±0.005 cos was ruled equivalent there
and stated as a thirteenth of what a *wrong subject* costs, so a wrong subject
is ~0.065 and **+0.0146 is 22% of one.** Entry 8 traded that against 1.98 days
of card on the strength of a subject metric that could not resolve it
(+0.023, CI through zero). The text vector can, and it says the merge is doing
work on the rows the cut was aimed at. **The cut is not taken and entry 8 is
deleted.**

The one block where the measurement backs a skip is `hf:lpc-4view`: 40,955 tier
>=1 rows at -0.0135, which is **0.22 days**. Not worth a predicate.

**The n=83 is the whole population, not a sample of it.** Only 83
`reddit:PixelArt` rows have a merged caption at all, because `attrs` has 251,747
of them still pending - so this number cannot be enlarged without running the
pass the entry wanted to cut. It is a bound taken at the only place it could be
taken, and both it and § 12b point the same way.

Repro:

```bash
grep -h "\[gpu\] attrs" logs/*.log | tail -40      # the rate, and nvidia-smi beside it
env PYTHONPATH=$PWD .venv/bin/python probes/tier_now.py
env PYTHONPATH=$PWD .venv/bin/python probes/probe_sweep.py outline viewpoint
taskset -c 8-19 env PAD_DEVICE=cpu PYTHONPATH=$PWD .venv/bin/python \
    probes/entry8_text.py 3000 reddit:PixelArt
.venv/bin/python -m pad probe --dry
```
