# § 14at. Balanced cards moved `dither`'s usable threshold by 34x in coverage (2026-09-07)


§ 14as could not run the within-bin check because the two strata were disjoint.
Two sessions on the balanced deck (261 non-`unclear` answers, bins 0-12) fixed
that. Per-bin positive rate, by deck:

| bin (`dither`) | corpus w | unbiased | balanced | top-first |
|---|---|---|---|---|
| .0001-.0018 | 0.086 | 0.00 (n=19) | 0.00 (n=17) | - |
| .0018-.0032 | 0.086 | 0.00 (13) | 0.04 (23) | - |
| .0032-.0056 | 0.084 | 0.07 (14) | 0.05 (21) | - |
| .0056-.010 | 0.084 | 0.00 (22) | 0.00 (12) | - |
| .010-.018 | 0.148 | 0.06 (31) | 0.00 (7) | - |
| .018-.032 | 0.159 | 0.05 (20) | 0.12 (17) | - |
| .032-.056 | 0.185 | 0.11 (28) | 0.11 (9) | - |
| .056-.10 | 0.092 | 0.05 (22) | 0.06 (16) | - |
| .10-.18 | 0.032 | 0.20 (15) | 0.25 (20) | - |
| .18-.32 | 0.019 | 0.60 (5) | 0.52 (29) | - |
| .32-.56 | 0.012 | 0.33 (6) | **0.74 (27)** | - |
| .56-1.0 | 0.007 | 1.00 (3) | 0.80 (30) | - |
| 1.0-1.8 | 0.003 | - | 0.88 (33) | - |
| 1.8-3.2 | 0.001 | 0.00 (1) | - | 1.00 (43) |

(bin labels are the log-spaced edges x10^-2 from bin 4 down; the first four rows
are x10^-4.)

**The check runs and it passes, with a real bound now.** Over the 11 bins with
n>=5 in both - **98.8% of corpus weight** - balanced minus unbiased is
**+0.0122 [-0.0370, +0.0639]** at 564 stratum labels (it read +0.0104 [-0.0454,
+0.0758] at 261, so the point estimate held and the bound kept narrowing). That
is an eighth of the prevalence it estimates (0.0955), and the interval now rules
out any bias above 0.7x that prevalence. It was +0.0452 [-0.0637, +0.1692] over
23.4% of weight two sessions earlier. The two decks are
interchangeable within a bin; the reweighting is sound.

Efficiency: 261 balanced cards cover **0.997** of corpus weight where 215
top-first cards covered **0.001**.

**Precision at coverage** (unbiased + balanced, top-first excluded):

| >= `dither` | corpus rows | precision |
|---|---|---|
| 0.0100 | 52,625 | 0.479 [0.405, 0.555] |
| 0.0178 | 30,264 | 0.654 [0.568, 0.734] |
| 0.0316 | 16,752 | 0.729 [0.643, 0.810] |
| **0.0562** | **8,122** | **0.761 [0.678, 0.838]** |

Against the shipped § 14an number - **0.861 [0.809, 0.904] at >= 0.30, over 239
rows**. This is a **trade, not a free lunch**, and the first reading of it here
was too kind: with 96 balanced cards the estimate was 0.817 [0.710, 0.896] and
the intervals overlapped comfortably; with 261 it is 0.761 and they barely
touch. `>= 0.056` is about **0.10 of precision cheaper for 34x the rows**. Which
one ships depends on what the token is for - a purity filter for a training
subset wants 0.30, a `dithered` facet on 8,122 images wants 0.056 - and the
point is that the choice now exists, where the top-first deck could only ever
offer one end of it.

Not to be over-read: the curve is a plateau from 0.032 up (per-bin 0.74, 0.80,
0.88), so the exact cut inside it is arbitrary. And **nothing at or above 0.10
is estimated here** - bins 13-15 hold exactly one non-top-first label. Bins 14
and 15 are 82.5%/83% enumerated by the old deck, so their rates are near-census
and fine; bin 13 is the top 43 of 716 and is not. The balanced deck reaches bin
13 only *after* the sparser ones, because the draw counts all 44 labels already
there regardless of which deck wrote them - it is 20 of the next 400 cards, and
672 unlabelled rows remain in it. Three sessions on, bin 13 still has **one**
non-top-first label, and it is what makes the `>= 0.10` row of the curve read
0.661 [0.585, 0.736]: bin 13 carries 24% of the weight above that cut on the
strength of that single answer. The number is an artifact of one card, not a
fall in precision above 0.056.
