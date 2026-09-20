# § 14cu. What the suspects model is worth as a training-set filter, and a nonlinear head (2026-09-13)


The target changed: the corpus feeds an image-generation fine-tune, so the
question is no longer only "may a rule retire this" but "what may we train on".
Agreed with the owner: three tiers - **train** (kept set at most 2% bad),
**hold** (stays in the store, unused), **retire** (the existing BAR 0.95). The
yardstick is the share of *good* images the train tier can keep under the 2%
cap, read on uniform cards only, each scored by a fit that never saw it.

**1. The logistic cannot serve the train tier.** 991 uniform cards, 43.8%
reject, scored by a fit on the 9,785 biased cards (`probes/suspects_curve.py`).
It is nearly binary rather than uncertain: 478 cards at p < 0.1 are 4% reject,
327 at p >= 0.99 are 89% reject - so ~11% of a third of the corpus is good and
sits at the top of the score. Rejecting the top 50% leaves the kept set 5.1%
bad [3.3%, 7.4%] and loses 15.6% of good images; reaching ~2-3% bad costs
30-50% of them. Recalibrating does not move that: it is a ranking problem.

**2. Gradient boosting ranks and calibrates better on the same features.**
`probes/suspects_heads.py`, five folds over the uniform cards, each trained on
all biased cards plus the other four folds:

| cards | head | AUC | log loss | good kept at 2% bad | AUC vs logistic, paired 95% |
|---|---|---|---|---|---|
| 10,839 (992 uniform) | logistic | 0.931 | 0.486 | 27.4% | |
| | HistGradientBoosting | 0.958 | 0.304 | 70.4% | |
| | MLP (5-seed ensemble) | 0.943 | 0.503 | 65.1% | |
| 9,156 with a file (974 uniform) | logistic | 0.932 | 0.516 | 19.0% | |
| | HistGradientBoosting | 0.953 | 0.326 | 57.7% | +0.021 [+0.010, +0.032] |
| | MLP | 0.944 | 0.509 | 69.0% | +0.012 [+0.003, +0.022] |

"Good kept at 2%" is the target's own number and too coarse to rank heads
with: ~20 bad cards decide where the prefix last crosses the cap, and gbm's
+33% over the logistic came back [-6%, +67%]. AUC and log loss are the
readable comparison; gbm wins both.

**3. DINOv3-L adds nothing measurable on top of SigLIP2.** All 9,164 card
files embedded (`probes/suspects_embed_cards.py`, 206 img/s, so a corpus pass
would be 1.9h) and appended: logistic 0.924 (worse - 2,198 columns on 9k
cards), gbm 0.955 against 0.953 without, MLP 0.944 against 0.944. The paired
intervals above are about +-0.011 AUC wide, so an effect below ~0.01 is
invisible to 974 uniform cards: the claim is "not worth a 1.9h pass at this
label count", not "no information".

**What follows, and why in this order** (TODO entries 46-49). Two embedders as
different as SigLIP2 and DINOv3 plateau at the same AUC, which points away from
model capacity and towards two other ceilings: how consistently a person
answers a borderline card, and pixel detail a 384px resize discards. So the
cheap ceiling is measured before the expensive model is built:

* **46 - the head.** Swap the logistic for gradient boosting in the round loop.
  Every round and every tier reads its ranking, so it lifts everything else.
* **47 - self-agreement.** Re-deal ~200 answered cards blind. If a person
  disagrees with themself on 10% of borderline cards, no model beats that and
  the 2% train tier has to be reached by *holding* the borderline, not by
  classifying it.
* **48 - style loss.** The `style` facet is filled on ~5k images, so it cannot
  say whether a style vanishes. The owner's proposal is the neighbourhood: if
  the good images a tier drops are near each other and their whole neighbourhood
  goes, that is a style lost, not scattered noise. Made concrete as ~1,000
  k-means clusters over the SigLIP2 vectors, each cluster's share reaching the
  train tier, and cards dealt from the clusters that empty out - a cluster of
  photos *should* empty; a cluster the person would keep is the loss. SigLIP2
  groups by content more than rendering, which is the known weakness of the
  proxy.
* **49 - a fine-tuned image model**, only if 46-47 leave a gap between the head
  and the person's own agreement.
