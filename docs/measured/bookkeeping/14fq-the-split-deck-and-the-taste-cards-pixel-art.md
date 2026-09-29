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
