# § 14jj. Out of sample the filter holds on merge + image and mostly vanishes on stored qwen3-vl, and a combiner fitted on the owner's chips does not move the cut (2026-10-18)

todo/140 (a). The owner's caption chips went from § 14hy's 783 on 63 images
to **1,845 on 138 (546 absent)**, of 2,572 dealt on 204 cards.
`probes/caption_invented.py` `owner`, `filt`, `held`, `combine`. All figures
are from one snapshot of the deck, taken 2026-10-18.

## What did not move

* **Judge**:
  * Recall of the owner's absent nouns is 203/546 = **0.372 [0.331, 0.414]**
    (§ 14hy: 0.377).
  * It says no to 0.055 [0.044, 0.069] of present nouns.
  * AUC 0.826 [0.800, 0.848].
* **Head**: head:plain 0.772 and head:feature 0.780.
* **Arms writing the noun**: 0.745.
* **Other captioners writing it**: 0.642.
* **The cut**: at 0.80 of present nouns kept, head + 4 x judge leaves
  0.118 [0.100, 0.138] absent among kept, against 0.137 for the judge and
  0.157 for the head.
* **Unpaired arm rates** (absent per noun):
  * stored qwen3-vl 0.180 (140 cards);
  * strict 0.170;
  * merge + image 0.187;
  * the backlog's merge without qwen3-vl 0.267;
  * long strict 0.340, with one in all 23.
  * No prompt moves the rate.

## The filter on cards the cut never saw

`caption_invented.cut` places its two numbers on the chips that then grade
the arm (§ 14hy's first caveat). `held` splits the cards:

* **fit**: cards with any chip answered before 2026-10-11, i.e. § 14hy's
  deck.
* **held-out**: cards with no chip answered before that date.

Rows are paired on cards whole for both the arm and its base, absent per
noun, bootstrapped over images (2000 resamples, seed 0).

| arm vs base | fit | held-out | present kept (held-out) |
|---|---|---|---|
| stored qwen3-vl filter | 0.215 -> 0.145, −0.070 [−0.118, −0.031] (59) | 0.140 -> 0.126, **−0.014 [−0.056, +0.012]** (59) | 0.915 |
| stored qwen3-vl drop | −0.125 [−0.184, −0.068] | −0.058 [−0.112, −0.009] | 0.690 |
| merge + image filter | 0.219 -> 0.141, −0.077 [−0.111, −0.047] (51) | 0.148 -> 0.091, **−0.057 [−0.086, −0.030]** (62) | 0.922 |
| merge + image drop | −0.134 [−0.196, −0.077] | −0.085 [−0.124, −0.051] | 0.533 |
| merge + image verify vs merge + image | −0.025 [−0.041, −0.009] | −0.032 [−0.051, −0.015] | 0.979 |
| strict vs stored qwen3-vl | +0.033 [−0.019, +0.087] (47) | −0.047 [−0.099, +0.007] (51) | 0.98 |

* **Merge + image filter replicates.**
  * Held out, it removes 0.39 of the inventions (0.148 -> 0.091) for 0.08
    of the present nouns.
  * The fit-card reading is inside the held-out interval.
* **The stored qwen3-vl filter does not replicate at § 14hy's size.**
  * Fit cards read −0.070; the held-out point estimate is a fifth of that.
  * −0.070 lies outside the held-out interval. The interval's far end,
    −0.056, would be 0.40 of the held-out base, so the gain is bounded
    rather than zero.
  * So § 14hy's 0.199 -> 0.121 was mostly the cut fitting its own chips.
  * Pooled over all 118 cards it now reads 0.180 -> 0.136.
* **The held-out base is cleaner** (0.140 against 0.215), so part of the
  shrink is a floor: fewer inventions per stored caption leave less to
  remove.
* **Prompts are still nothing.**
  * The strict prompt flips sign between the halves.
  * Pooled, it is −0.004 [−0.042, +0.035] on 98 cards.
* **`drop` is still cleaner than `filter` but costs the caption**: it keeps
  only 0.53-0.69 of the present nouns.

## A combiner fitted on the owner's chips

`combine` takes the 1,725 chips every scorer reads, over 138 images. Its
features are:

* the judge's P(yes) and its logit;
* the head (plain, feature and zeroshot), and head:plain against the mean of
  its card;
* the number of arms writing the noun;
* the card's size;
* whether florence2 or wd-tagger names the noun.

Two models are fitted with GroupKFold(10) by image: a logistic (standardised,
inner CV for C) and LightGBM (150 trees, 7 leaves, lr 0.03, `n_jobs=4`). Both
are compared against `cut`'s hand-set head + 4 x judge (AUC 0.831), with
bootstraps over images.

| scorer | AUC vs head + 4 judge | absent at 0.80 present kept | diff |
|---|---|---|---|
| judge alone | −0.003 [−0.022, +0.016] | 0.137 | +0.020 [+0.001, +0.034] |
| logistic CV | +0.020 [+0.008, +0.032] | 0.110 | −0.008 [−0.025, +0.008] |
| LightGBM CV | +0.024 [+0.009, +0.039] | 0.104 | −0.013 [−0.028, +0.001] |

* **The fitted combiners rank better overall.**
* **At the operating point they are within ±0.03 of the hand weights.**
  * The bound is a quarter of the 0.118 the cut leaves.
  * No interval excludes zero, so the cut keeps its two hand-set numbers.
* **Ahead of the judge, the head earns its place only at the cut**: +0.020
  absent at the cut against nothing in AUC.

## What it changes

* **Entry 140 (a) is read**, and it narrows the filter to the merge-style
  captions.
* **On stored qwen3-vl no cheap arm lowers invention out of sample beyond a
  bound of ~0.06 per noun.** That leaves step 4 (teacher and student) or the
  ~0.14-0.18 rate as it stands.
* **The held-out halves are 59-62 cards.**
  * 727 of the 2,572 dealt chips are still unanswered.
  * Finishing the dealt cards tightens the stored qwen3-vl interval more
    than dealing new ones.
