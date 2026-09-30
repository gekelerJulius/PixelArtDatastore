## 100. Blind re-asks in every deck, and a soft label weighted towards the newest answer

* **Status quo** - one deck measures its own label noise: the reject deck's
  `again` cards (entry 47, `suspects.draw_reask`). You agreed with your
  earlier answer **87/100** on uniform cards and 79/100 on uncertain ones, and
  the flips ran **30 to 4 towards reject** - a stricter standard, not noise
  (§ 14cw). Every other label is one answer that is never checked: medium,
  kind, the SEEN four, pref, pairs. And the tables cannot hold a second one:
  `image_facts` is keyed (image, attr, source), `verdicts` (image, model), and
  `human_medium` is one column, so a re-ask today either overwrites or needs
  its own attr name (which is what `reject_suspect:again` is). The owner has
  said the medium labels are noisy and that their judgement has sharpened.
* **Improvement** -
  1. **An append-only answer log**: `answers(image_id, task, value, at,
     deck, reask)`. Every save in `browse_label` appends to it; the existing
     columns become what the log resolves to, so no reader changes. Nothing is
     deleted - a superseded answer is a row, as a retired image is.
  2. **5% of every deck's cards are blind re-asks** of the same task, drawn
     from answers at least 7 days old, rendered like any fresh card (the
     suspects deck's `AGAIN` flag is the pattern).
  3. **The label is soft, weighted linearly by recency**: the newest answer
     on an image weighs **twice the oldest**, the ones between evenly spaced -
     answer i of n weighs 1 + (i-1)/(n-1), so three answers are **1, 1.5, 2**
     (owner, 2026-09-27; replaced Fibonacci 1, 2, 3, 5, 8 the same day as too
     steep). One answer is that answer; not pixel art then pixel art is 2/3
     pixel art; pixel, pixel, not is (1+1.5)/4.5 = 5/9. For a multi-class task the
     label is the weighted vote share per class. Heads that take a weight
     (LightGBM, the logistic) train on the soft label; the rest take the
     argmax.
  4. **A per-task flip rate** on the dashboard, with its interval, split by
     direction (entry 47's table, for every task).
  5. **`medium:again` first, as a scheduled deck (entry 99)**: 200 uniform
     re-asks give the medium flip rate; then the old medium answers ranked by
     disagreement with the head's out-of-fold probability and with the
     deterministic evidence (`cleanlab.find_label_issues`, a dependency; and
     rules like "lossless, > 256 colours, no grid" from entry 104), served
     until the flip rate in the ranked band falls to the uniform one.
* **Yardstick** - the uniform flip rate per task. **Relabelling is worth hours
  where it is high**: at 3% the heads cannot hear it, at 15% it is the largest
  lever on the list. And the medium heads refit on the soft labels against the
  old ones, scored on the re-asked rows' newest answers, paired.
* **Code ready** - yes (2026-09-27). `answers` table (alembic 0006, backfilled
  from the four stores with their `at`), `pad/answers.py` (record, resolve,
  undo that deletes the row, `settle`: **a flip acts on the resolved label**,
  retire or restore - entry 47's "a re-ask never acts" is gone, owner), the
  5% mixer in every deck but proved copy/recolour (`browse_label._mix`, drawn
  from answers >= 7 days old whose file is on disk, retired images included),
  flip rates on the tally (`answers.flips`, also `pad reask`), `pad reask
  --reconcile [--apply]` (the historic re-asks acted retroactively), `pad
  reask --deal medium --uniform 200` / `--ranked 200` (cleanlab over the
  pixel head out of fold), `medium.fit(soft=True)`, and `probes/soft_medium.py`
  for the paired refit. `/pairs` mixes its own (`browse_review._mix_pairs`,
  judged pairs the exact test did not prove copy or recolour); its save had
  been broken since 2026-09-17 - the queue keyed a pair by its two paths and
  `dupes.judge` wants ids - and alembic 0007 put the 69 pairs stored larger id
  first back in order, which the queue never found judged.
* **Rolled out 2026-09-27** - 42,677 answers backfilled (891 of them
  re-asks); `--reconcile --apply` rewrote 505 store rows, retired the 58 live
  images whose re-ask now resolves to reject and restored the 17 a re-ask
  kept. `pad reask --deal medium` dealt 377 cards (200 uniform, 200 ranked,
  23 in both). Entry 47's pooled tally over the new log: 640/862 agree, 205
  keep->reject and 17 back; uniform alone 81/93.
* **Time** - labelling: the medium re-asks, then `probes/soft_medium.py`
  (minutes of CPU) and keep or drop `soft=True` on its interval.

**2026-09-29** - read (§ 14fn). Uniform medium flip rate, folded to the 1-D
card: **3.7% [0.008, 0.103]** between pixel art and not, or 13/92 counting
borderline. The ranked (cleanlab) band flipped **68/74**, and it has not
thinned by rank 100. So the relabelling lever is real, but only where cleanlab
points. The paired soft-label refit ties, at +0.0043 [-0.0082, +0.0161], so
`medium.fit` defaults to `soft=False`. Fixed along the way: flips compared
unfolded answers (225 read as 128), and a re-ask's "not pixel art" had
overwritten 93 kind labels. **Left**: the 80 unanswered ranked cards, then
`pad reask --deal medium --ranked 200` again until the ranked band's flip rate
falls toward the uniform one.

**2026-09-29, later** - the owner's older "pixel art" was partly a looser "raster
game asset" (§ 14fp: three blind samples, and model labels are right where they
say pixel art but find a third of it). The four medium answers are now one axis,
`medium.SCORE` 1 / 2/3 / 1/3 / 0, and `medium.pixelness` is its recency-weighted
mean, newest twice the oldest. An old "pixel art" scores 2/3 as it stands.
`pad reask --deal medium --split` dealt 717 of them to the front of
`/label?q=again`, to split true pixel art from the edge. **Left**: answer those,
then refit the pixel head on `pixelness` (borderline in, at 1/3) against the
hard label, paired, as § 14fn did for the soft share.

**2026-09-29, split deck read** (§ 14fq). 222 of the 717 are answered: 115
borderline, 54 true, 46 pixel, 7 not. A blind model is within one step of the
owner on 59/60, but one step lower. This deck's "borderline" is where the owner
puts PvZ paintings and 3D renders they once called pixel art, so borderline at
1/3 in the refit has a cost to measure, and it is not free. The taste card's
3-5s now read as pixel art (`medium.PREF`: a floor under `pixelness`, and a keep
at the gate). The head does not train on them: AUC -0.0010 [-0.0061, +0.0042],
log loss +0.0146 (`probes/pref_medium.py`). **Left**: the other 495 split
cards, then the refit.

**2026-09-29, borderline ruled a negative** (owner, § 14fq). Borderline is
treated exactly as not pixel art: it is retired and it trains as a 0
(`SCORE[BORDER]` is 0, and `labels` keeps the row). It survives only as a tag.
The refit on `pixelness` with borderline at 1/3 is dropped. A true-vs-rest head
is mostly the taste model already: `pref_pred` ranks the new true answers at AUC
0.864 [0.796, 0.924], and a dedicated 4-5 logistic adds +0.033 [-0.004, +0.072].
**Left**: the 495 split cards, which give a test set big enough to decide
whether that head is worth its own fit.

**2026-09-29, the refit measured** (§ 14fq). On the 3,154 answers since v4,
borderline as a 0 costs the pixel head AUC -0.0117 [-0.0224, -0.0009], so `fit`
leaves it out of both sides (`labels` still reads it as 0; it is still
retired). The refit beats v4 by AUC +0.1467 [+0.1224, +0.1711] and lands at
the next round, when `/label?q=medium`'s 374 open cards are done - after which
`gate_loss` mixes v4-banded cards with v5 populations until `:gate` cards are
dealt again. A true-pixel-art pick is `pref_pred >= 3.0` (29/39 [0.579, 0.870]
on split-deck answers, 1.23M live images); Dealt the same day: 100 uniform
cards over the pick's unanswered live images, `reask:medium` band
`true_pick` in `/label?q=again`, behind the split cards. **Left**: answer them;
the pick's corpus precision is the share answered true pixel art.

**2026-09-30, the re-ask deck answered** (§ 14fq). All 1,127 cards. The
true-pixel-art pick (`pref_pred >= 3.0`) is 51/100 [0.408, 0.611] true on a
uniform draw, and `pref_pred` ranks true at AUC 0.848 over 728 answers, which a
dedicated head does not beat, so none is fitted. **Left**: the 374
`/label?q=medium` cards, which start v5 when done.

**2026-09-30, refit on the new labels** (§ 14fq). Cross-fitted on the 3,255
answers since v4, a refit reaches AUC 0.910 against v4's 0.829 (+0.081
[+0.059, +0.105]). Borderline as a 0 now ties leaving it out (+0.0011
[-0.0074, +0.0092]) and wins log loss, so `fit` trains on it. **Left**: v5 is
still gated on the 374 `/label?q=medium` cards (`medium.pending`).
