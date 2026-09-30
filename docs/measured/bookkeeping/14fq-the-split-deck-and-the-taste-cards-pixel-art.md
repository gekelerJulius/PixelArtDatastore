## 14fq. The split deck: half the old "pixel art" is the edge, a model orders it as the owner does one step lower, and the taste card's 3-5s add no pixel-art signal

*2026-09-29, the first 222 answered `--split` re-asks; a blind sample of 60
in the session scratchpad (the model's calls written before the answers were
opened); `probes/pref_medium.py`. Entry 100.*

**How the old "pixel art" split.** Of 717 dealt, 222 are answered:

| new answer | cards | share |
|---|---|---|
| borderline | 115 | 0.518 [0.450, 0.585] |
| true pixel art | 54 | 0.243 [0.188, 0.305] |
| pixel art | 46 | 0.207 [0.156, 0.267] |
| not pixel art | 7 | 0.032 [0.013, 0.064] |

So § 14fp's reading holds: about half of what the owner called pixel art
before `TRUE_SINCE` is the edge of the medium. Each borderline answer retired
its image (`answers.RETIRE`). `pixelness` places those images at 0.44, since
the old 2/3 still carries half the newest answer's weight. It places pixel art
re-answered as true at 0.89.

**A blind model on the same cards.** 60 answered split cards, uniform by
hash, were judged under § 14fp's protocol against the owner's new answer:

| measure | agreement |
|---|---|
| exact 4-way | 17/60 [0.175, 0.414] |
| within one step on the axis | **59/60 [0.911, 1.000]** |
| exact after moving the model one step up | 58/60 [0.885, 0.996] |
| keep (true/pixel) vs retire (borderline/not) | 51/60 [0.734, 0.929] |
| model says true, owner says true | 7/8 [0.473, 0.997] |
| model says true, owner says pixel art | 8/8 |
| owner says true, model says true or pixel | 10/10 [0.692, 1.000] |

The disagreement is almost entirely a constant offset. Where the model says
not pixel art, the owner says borderline 30 times out of 32. These are Plants
vs Zombies paintings, pre-rendered 3D sprites, painted icons and a Paper Mario
meme, all cards the owner had called pixel art once. Where the model says
borderline, the owner says pixel art 8 of 16 times; these are aliased MS
Paint drawings. The ordering is shared and the owner's scale sits one step
higher, which fits a re-ask anchored by its own earlier "pixel art". **So on
this deck "borderline" holds images that another deck would call not pixel
art.** Training on `pixelness` with borderline at 1/3 would teach that a PvZ
painting is a third pixel art. That is the cost to weigh in the paired refit
entry 100 leaves.

**The taste card's 3-5s as pixel-art labels.** The owner's reading is that a
3-5 on the taste card calls the image pixel art, and a 4 or 5 true pixel art,
because that card has its own not-pixel-art key. `medium.PREF` records this.
There are 4,493 such images outside the bulk decks (3,166 true, 1,327 pixel),
and none of them has a medium answer. Paired on the medium card's own 4,736
pixel/not answers, cross-fitted in five folds by variant family, the pixel
head was trained with and without them:

| arm | log loss | AUC |
|---|---|---|
| medium labels only | 0.2584 | 0.8965 |
| plus 4,389 pref-only rows | 0.2730 | 0.8955 |
| **difference** | **+0.0146 [+0.0100, +0.0191]** | **-0.0010 [-0.0061, +0.0042]** |

With the scores the head ranks no better: the AUC bound is ±0.005, a
twentieth of the 0.10 it still misses. It is worse calibrated, 6% more log
loss, because the added rows are all positives from a deck drawn from the
live corpus. So `medium.fit` and `answers._quality` read
`labels(pref=False)`. The scores still have two jobs that need no fit:

* they are a floor under `pixelness`;
* they keep an owner-scored image out of `retire_gate`.

They are also the one large source of *true* pixel art, 3,166 rows against the
split deck's 54. That makes them the data for a true-vs-rest head, if one is
ever wanted.

**Borderline is a negative (owner, same day).** Given the offset above, the
owner ruled that borderline is treated exactly as not pixel art: it is retired
(as it already was) and it never trains as a positive. The value is kept only as
a tag, "not completely unlike pixel art", for later use. So `SCORE[BORDER]` is 0,
and `labels` makes a borderline answer a not-pixel-art row instead of dropping
it. That turns 702 rows into negatives, for 17,976 labels (11,757 positive).
The kind head keeps it out of its classes, as it does NOTPIX. The refit on
`pixelness` with borderline at 1/3, which entry 100 had left to do, is dropped.

**The taste model already ranks true pixel art.** On the 171 post-`TRUE_SINCE`
medium answers that have a stored `pref_pred` (46 true), with none of them in
its training set (`probes/true_pref.py`):

| scorer | AUC, true vs rest |
|---|---|
| stored `pref_pred` | 0.8643 [0.7964, 0.9235] |
| `pref.model` refit, ridge on 1-5 | 0.8313 [0.7567, 0.8981] |
| balanced logistic, 4-5 vs 1-3 | 0.8647 [0.7974, 0.9237] |
| logistic minus ridge | +0.0334 [-0.0038, +0.0723] |

The median `pref_pred` is 3.24 for true pixel art and 2.21-2.51 for everything
else. So a true-vs-rest head is mostly the taste model under another name. A
head trained on that exact question gains at most 0.07 AUC, and 171 cards cannot
separate that gain from zero. The split deck's 495 open cards give the larger
test set that would.

**Borderline as a 0 costs the pixel head ranking, so it trains on neither side**
(`probes/border_medium.py`). The test rows are the 3,154 medium-card answers
v4 never saw (first answered after v4 froze on 2026-09-21, 11.3% pixel art,
620 borderline), cross-fitted in five family folds, truth read the owner's way
with borderline as 0. Three arms, paired:

| Arm | Log loss | AUC |
|---|---|---|
| v4 as stored | 0.3937 | 0.6635 |
| refit, borderline rows left out | 0.3129 | 0.8219 |
| refit, borderline as 0 | 0.3000 | 0.8102 |

Borderline as 0 against leaving it out: log loss **-0.0129 [-0.0195, -0.0063]**
(calibration on the borderline rows themselves) but AUC **-0.0117 [-0.0224,
-0.0009]**, and on the 2,534 non-borderline rows AUC -0.0163 [-0.0274,
-0.0048]. The gate cuts on the ranking, so `fit` leaves borderline out; `labels`
still reads it as 0 and it is retired. The refit against v4 is AUC **+0.1467
[+0.1224, +0.1711]**: v4 is a week and a third of the answers behind. It lands
at the next `next_round`, which `/label?q=medium` runs when its 374 open cards
are done. A caveat for that round: `gate_loss` reads each band's pixel-art rate
from cards banded by the score *at deal time* (v4) and scales it by the band's
population under the *current* score, so after v5 rescores the corpus the
bound mixes two models until `:gate` cards are dealt under v5.

**A true-pixel-art pick is `pref_pred` alone** (`probes/true_rule.py`). On the
171 split-deck answers since TRUE_SINCE, `pref_pred >= 3.0` picks 39 at
precision 29/39 [0.579, 0.870] with recall 29/46; >= 3.25 is 22/28 [0.590,
0.917] at recall 22/46. P(pixel art) >= 0.5 removes almost nothing:
1,227,175 of the 1,229,303 live images at >= 3.0, and 827,903 of 828,904 at
>= 3.25. The precision is conditional on the owner once having called the
image pixel art, so the corpus's is for a uniform deck over the pick to say.

**The deck answered (2026-09-30).** All 1,127 `reask:medium` cards, newest
answer per image:

| Band | n | true | pixel | borderline | not |
|---|---|---|---|---|---|
| split (old "pixel art") | 717 | 148 | 116 | 170 | 283 |
| true_pick (uniform over `pref_pred >= 3.0`) | 100 | 51 | 19 | 16 | 14 |
| ranked (cleanlab) | 105 | 6 | 7 | 34 | 58 |
| uniform | 162 | 0 | 2 | 12 | 148 |

**The pick's corpus precision is 51/100 [0.408, 0.611]** true pixel art, and
70/100 at least pixel art; the other 30 were retired as they were answered.
That is below the split-deck estimate (29/39) because that one was conditional
on an old "pixel art". Over the whole deck (728 answers since TRUE_SINCE, 176
true, the true_pick 100 included) the stored `pref_pred` ranks true against
the rest at **AUC 0.8476 [0.8168, 0.8785]**, and a dedicated 4-5 logistic
reaches 0.8413 [0.8083, 0.8730] (`probes/true_pref.py`): no separate true head.
`true_rule.py`'s precision column now includes the true_pick cards, which all
sit at >= 3.0, so quote the uniform 51/100 for the pick and not that column.

**Borderline back in as a 0 (2026-09-30).** `probes/border_medium.py` again,
now that the split deck is answered: 13,687 labelled rows, 3,255 test rows
first answered after v4 (5.7% pixel art, 672 borderline), five family folds.

| Arm | log loss | AUC |
|---|---|---|
| v4 | 0.3335 | 0.8288 |
| refit, borderline left out | 0.1941 | 0.9091 |
| refit, borderline as 0 | 0.1753 | 0.9102 |

Borderline as 0 minus left out: **AUC +0.0011 [-0.0074, +0.0092]** - a bound
a ninth of the refit's gain over v4, +0.0814 [+0.0587, +0.1053] - and log
loss **-0.0188 [-0.0226, -0.0150]**. The -0.0117 of 2026-09-29 was measured
before the split deck's 170 borderline answers existed. `fit` now trains on
`labels` as they are, borderline a 0, which is also the owner's ruling.
