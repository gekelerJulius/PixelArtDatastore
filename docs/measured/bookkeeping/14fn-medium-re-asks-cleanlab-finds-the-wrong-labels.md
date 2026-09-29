## 14fn. Medium re-asks: 3.7% flip on uniform cards, 92% where cleanlab points, and soft labels tie hard ones

*2026-09-29, `pad reask` (the flip tally), `probes/soft_medium.py` (the paired
refit). Entry 100.*

**First, a counting bug.** `answers.flips` compared answers raw, and the
medium card changed vocabulary on 2026-09-21: nine kinds became pixel art /
not pixel art / borderline. "3d render" then "not pixel art" is the same
answer given twice, but it counted as a flip, and the tally read **225/264
flipped**. Read through `medium.fold` it is **128/264**. The same resolution
also cost the kind head a label: a re-ask that resolves to "not pixel art"
overwrote the kind in `human_medium`, so `medium.labels` now takes the kind
back from the answer log (93 rows).

**The flip rate, by why the card was dealt.** The 2026-09-27 deal wrote every
card's band as `medium`. The uniform deal ran first and the ranked deal 15
seconds later, so the deal time tells them apart, and the rows now say which.

| band | re-asked | flipped | 95% CI |
|---|---|---|---|
| uniform | 92 | 13 | [0.077, 0.230] |
| audit (§ 14fc rules) | 61 | 40 | [0.523, 0.773] |
| ranked (cleanlab) | 74 | **68** | **[0.832, 0.970]** |
| mixed into decks (5%) | 37 | 7 | |

On the uniform cards, 10 of the 13 flips run to or from borderline, a value
the old card did not offer. Between pixel art and not pixel art the owner
flipped 3 times in 82 cards, **3.7% [0.008, 0.103]**. By entry 100's own
scale that is "at 3% the heads cannot hear it", with an upper bound of 10%.
**Where cleanlab points, the old label is wrong 92% of the time**: 33 not →
pixel art, 27 not → borderline, and 6 pixel art → not. The ranked band has
not thinned: 37/39 flipped in ranks 0-49 and 26/30 in ranks 50-99, and 80 of
its cards are still unanswered. So entry 100's rule (serve ranked cards until
their flip rate falls to the uniform one) is nowhere near its end. The audit
rules land between the two, at 66%.

**Soft against hard, paired.** Five folds over the 208 re-asked rows with a
pixel / not newest answer. Each arm trains on every other labelled row (72 of
them soft) and is scored on the held-out rows' newest answer:

| arm | log loss | AUC |
|---|---|---|
| hard | 0.3051 | 0.9236 |
| soft | 0.3095 | 0.9182 |

soft - hard **+0.0043 [-0.0082, +0.0161]**. The half-width 0.0122 is 4% of
hard's own loss, so a gain from soft labels above 0.008 is ruled out, and
soft is more likely a small loss. `medium.fit` defaults to `soft=False`.
Few rows have more than one answer, so the soft arm barely differs from the
hard one. What does move the labels is the ranked re-asks, which rewrite the
hard label itself.
