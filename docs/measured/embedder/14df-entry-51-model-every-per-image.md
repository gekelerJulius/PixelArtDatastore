# § 14df. Entry 51: one model for every per-image judgement gains nothing from the other tasks' labels (2026-09-14)


Seven tasks a person answered per image, each scored on its own head's
protocol and paired against that head (`probes/multitask.py`, three seeds, a
paired bootstrap per seed averaged; `probes/multitask_compare.py --within` for
the arm-against-arm rows). A test image leaves *every* task's training side
with its shape and variant families and anything at cosine >= 0.97 to it,
because `medium.labels` reads the suspects keeps and an image's pixel label is
its reject answer by another name. Features are the stored ones: the card's
scalar snapshot (today's corpus z where there is no card), medium v2's 122
prompt cosines, and the SigLIP2 vector.

Labels: reject 17,130, pixel 6,662, kind 1,019, dither 811, edges 523,
viewpoint 263, outline 204. Of 19,424 labelled images **1,868 carry two tasks
or more**, and those pairs are almost all SEEN with SEEN - which is where a
correlation could have paid and where the labels are thinnest.

| task (metric) | today's head | per-task LightGBM | + other tasks' OOF (stack) | shared MLP |
|---|---|---|---|---|
| reject (AUC) | 0.9863 | +0.0000 [-0.0013, +0.0014] | +0.0002 [-0.0012, +0.0017] | **-0.0055 [-0.0090, -0.0023]** |
| pixel art (AUC) | 0.9904 | +0.0007 [+0.0002, +0.0012] | +0.0009 [+0.0003, +0.0015] | -0.0001 [-0.0013, +0.0010] |
| kind (balanced acc.) | 0.7250 | -0.0171 [-0.0524, +0.0172] | -0.0155 [-0.0515, +0.0195] | -0.0117 [-0.0393, +0.0155] |
| outline (acc.) | 0.7337 | +0.0065 [-0.0441, +0.0556] | +0.0082 [-0.0425, +0.0572] | -0.0049 [-0.0507, +0.0425] |
| viewpoint (acc.) | 0.6578 | -0.0025 [-0.0431, +0.0380] | +0.0063 [-0.0317, +0.0456] | -0.0165 [-0.0532, +0.0190] |
| dither (acc.) | 0.8126 | +0.0275 [+0.0029, +0.0526] | +0.0296 [+0.0045, +0.0555] | +0.0206 [-0.0008, +0.0411] |
| edges (acc.) | 0.6660 | +0.0210 [-0.0064, +0.0510] | +0.0268 [+0.0006, +0.0542] | +0.0000 [-0.0268, +0.0255] |

**What the other tasks' labels are worth** is the pair that holds features and
learner fixed:

| task | stack - LightGBM | MLP - single-task MLP |
|---|---|---|
| reject | +0.0002 [-0.0012, +0.0015] | +0.0017 [-0.0005, +0.0042] |
| pixel art | +0.0002 [-0.0003, +0.0007] | +0.0023 [+0.0009, +0.0039] |
| kind | +0.0016 [-0.0203, +0.0241] | +0.0127 [-0.0172, +0.0429] |
| outline | +0.0016 [-0.0327, +0.0359] | -0.0082 [-0.0425, +0.0294] |
| viewpoint | +0.0089 [-0.0228, +0.0406] | -0.0139 [-0.0507, +0.0215] |
| dither | +0.0021 [-0.0132, +0.0169] | +0.0099 [-0.0103, +0.0284] |
| edges | +0.0057 [-0.0153, +0.0262] | +0.0006 [-0.0249, +0.0249] |

Read with its bounds, and they split in two:

* **On the two big tasks it is an equivalence.** Stacking is within
  +-0.0015 AUC on reject and +-0.0007 on pixel art - a fiftieth and a
  hundredth of what a held-out source costs the pixel head (r/IndieDev 0.919
  against 0.987 pooled, § 4g). The MLP's one interval clear of zero (+0.0023 on
  pixel art) is it recovering from reject's labels what it loses by being an
  MLP: the shared net still sits at base, and the single-task one below it.
* **On the four SEEN tasks the probe is blind, not negative.** At 204-811
  labels the intervals are +-0.02 to +-0.04 of accuracy - as wide as every
  difference argued about on those attributes - so "no gain" there is "no gain
  this big", and 1,868 overlapping images are not enough to say more.

**The shared MLP loses reject** by -0.0055 [-0.0090, -0.0023] AUC at log loss
0.213 against 0.153, and the single-task MLP by more (-0.0072). That is § 14cu's
finding again with six more tasks attached: a net over a 1,300-wide stored
vector does not match a booster on 17k cards.

**Against what dither and edges ship, not the probe.** The `base` column for
the SEEN four is `facets`' logistic probe, which neither of these uses. The
shipped `stats.dither` cut at 0.0562 scores 0.8446 on the same test rows, and
the stack is **-0.0025 [-0.0304, +0.0259]** against it: a learned head over
1,300 features is not better than one number. Edges' source-majority rule is
0.5768, which the stack beats by +0.116 [+0.073, +0.160] pooled - and **inside
`reddit:PixelArt`, where the bar is, the stack reads 0.557 on 235 answers
against a 0.570 majority**; today's probe 0.535. § 14bn's reading stands: the
pooled gain is provenance.

**Throughput** is not a constraint on any arm. Head-only on 100k rows: one
booster 1.45M img/s on CPU, the stack's eight boosters 187k, the MLP
1.3-2.8M on the card; the cost of scoring the corpus is reading the vectors,
which every arm shares.

**The near-copy rule is expensive.** Cosine >= 0.97 to a test image removes
**5,792 rows beyond the test families per fifth of the set** (9,718 of 19,640
excluded for 3,926 held out): the labelled set is dense in near-copies, which
is the reason the rule exists (§ 14cq) and also why every cross-task arm here
trained on half the rows the deployed one would see.

Adoption is the owner's call per task; nothing here is wired. The candidates
are small: per-task LightGBM over the wider features on pixel art (+0.0007
AUC) and dither's probe (which the shipped cut already matches). This run is
the baseline entry 52 reads against (`multitask.json` in the store).
