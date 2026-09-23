# § 12d. The three facets entry 8 turns on, on the calls that were paid for (2026-09-05)


§ 12b left entry 8 blocked on one question: the merge adds +0.023 [-0.034,
+0.079] on tier >=1, so the case for keeping the call there rests on `medium`,
`perspective` and `style`. Two things decide whether those are worth 3.1 days -
whether the field varies at all, and whether something cheaper already predicts
it. Both are answerable off stored columns with no card. Features are
wd-tagger's tags plus florence2's caption plus four image stats, out-of-fold
over `GroupKFold(5)` on `variant_id`, 2,454 images with `inherited = 0`.

| field | tier 0 majority | tier >=1 majority | classes | majority | oof acc |
|---|---|---|---|---|---|
| `medium` | 0.995 digital painting | 0.975 | 2 | 0.991 | **0.991** |
| `perspective` | 0.380 front-facing | 0.505 | 6 | 0.430 | **0.588** |
| `style` | 0.291 pixel art sprite | 0.257 | 11 | 0.374 | **0.563** |

**`medium` is a constant with a 0.96s price.** 99.1% of the rows say "digital
painting" and a bag of tags reproduces it exactly - 0.991 against a 0.991
majority, which is the model predicting the mode and being right, not a
recovered signal. Whatever the merge is doing on this field, it is not
distinguishing images. `human_medium` exists for the case where it matters and
is set by a person.

**`style` is half phrasing.** The 11 values are synonyms of each other, and
asked word by word - which is how a consumer would condition on it - every
discriminative one is recoverable from tags alone: `grid` 0.991, `rpg` 0.870,
`8-bit` 0.859, `icon` 0.856, `game` 0.855, `sprite` 0.761, `pixelated` 0.792.
The classifier's 0.563 against 0.374 is what is left after the synonym choice,
and the synonym choice is not information.

**`perspective` is the one field the call actually writes**, and it is the
weakest of the three by information and the strongest by residue: 0.588 against
a 0.430 majority, so a cheap pass recovers 28% of the headroom and the merge
holds the rest. Six real values, H=2.1 at both tiers, no escape hatch (§ 12b).

So the facet half of entry 8's trade is one field, not three. That does not
decide the entry - a cheaper pass still has to be built and scored - but the
thing being protected is much smaller than "but the facets are reliable there".

**The first run of this measured the wrong 6,233 rows, and the fold structure
is what caught it.** Read over `image_facets` whole, the sample is 31% one
variant family: 1,992 recolours of the same abstract grid, all inheriting one
representative's answer. `GroupKFold` put every positive of the commonest
`style` value in a single test fold and the pooled AUC for "abstract" came back
**0.415** while "geometric" - a label differing on 56 of 6,343 rows - came back
0.873. Neither number meant anything. `attrs` runs once per family and the
members inherit (`variants.SHARED`), so the denominator for any question about
what a call is worth is `inherited = 0`; the whole-view read also drags § 12b's
own degeneracy percentages, which were taken the same way. Two labels that
differ on 0.9% of rows cannot differ by 0.46 of AUC, and that impossibility is
cheaper to notice than the contamination behind it.

**Repro** (no card, ~4 minutes on the E-cores):

```bash
taskset -c 8-19 env PYTHONPATH=$PWD PAD_DEVICE=cpu OMP_NUM_THREADS=12 \
  .venv/bin/python probes/entry8_rep.py
```
