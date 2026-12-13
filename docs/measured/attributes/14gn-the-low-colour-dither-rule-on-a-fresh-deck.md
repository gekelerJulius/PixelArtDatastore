# § 14gn. On a fresh deck scored with the rule as written, the <=4-colour dither branch reads AUC 0.977 against 0.576 for the old rule, and its score climbs by quartile 2/18 -> 14/20 (2026-10-02)

Entry 107 changed `dither.of` at <=4 colours to count 3x3 checker patches
with no colour limit. That rule was picked on the cards that chose it (the
low-colour deck), so the shipped code needed one deck it had not seen.

**Setup** (`probes/dither_ncol.py bands`, then `tally2`, CPU).

- **Sample.** A fresh md5 sample of 20,000 live stills at 2-4 true colours,
  none with a human `dither` answer, scored with the shipped `dither.of`.
- **Deck.** 20 cards at score 0 and 20 from each quartile of the positive
  scores (cuts 0.0001, 0.0005, 0.0047). The bands hold 17,105 / 724 / 722 /
  725 / 724 of the sample, so 14.5% of low-colour stills score above 0.
- **Weighting.** Each card is weighted by its band's share of the sample.
  The bootstrap resamples within bands.
- **Answers.** The owner answered at `/label?q=attrs&focus=dither`: 96
  answered, 3 unclear, 29 dithered.

```
dithered by band   zero 0/20   q1 2/18   q2 4/20   q3 9/18   q4 14/20

                         AUC     vs now                  credits dithered / not
NEAR=120 (old rule)      0.576                           28% / 15%
2x2, no limit            0.926   +0.351 [+0.228, +0.465] 100% / 77%
3x3, no limit (shipped)  0.977   +0.401 [+0.298, +0.504] 100% / 10%
```

**Reading.**

- **The shipped rule holds out of sample.** 0.977 here against 0.990 on the
  deck that picked it. The palette-size taper is again irrelevant: every
  split ties at <=4 colours.
- **Score 0 misses nothing the deck can see.** 0/20, so the miss rate in
  the zero band is under 0.168 (exact 95%). That band is 85% of the
  population, so the bound is loose: up to ~14% of low-colour stills could
  be dithered and scored 0 without this deck noticing.
- **Above 0 is not "dithered".** Weighted over the bands, about 38% of the
  positive scores are dithered. Precision rises with the score: q1 0.11
  [0.01, 0.35], q4 0.70 [0.46, 0.88]. The score ranks, but it does not
  threshold at 0. Any reader of `stats.dither` that treats > 0 as a tag is
  wrong at low colours, and it was wrong before the change too (the old rule
  credited 15% of the not-dithered images).

Entry 107 is done. A refit of whatever reads `stats.dither` stays the
owner's call.
