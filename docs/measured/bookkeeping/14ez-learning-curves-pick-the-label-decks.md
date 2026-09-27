## 14ez. Learning curves pick the label decks: the SEEN four climb, the rest are flat

`probes/label_curves.py`, 2026-09-27, CPU (`taskset -c 8-19`, 63 min). Entry
99 asks which question a card should go to. Each head, as it ships (entry 51's
`base` arm in `probes/multitask.py`), on its own protocol's folds and test
rows, three seeds - trained on a random 25/50/75/100% of each fold's training
side. The test side never shrinks, so the four points differ only in how many
labels the head saw. The pref head is § 14el's weighted ridge, macro F1 on the
rounded score, over `pref_curve`'s variant-family folds.

A log fit, score = a + b ln(n), turns each curve into a price: at n labels the
next 100 buy 100 b / n, and doubling the labels buys b ln 2. The target a
deck is proposed at is the n where 100 cards buy **0.002**, a tenth of the
±.02 interval the SEEN heads are read at.

| task | labels | 25% | 50% | 75% | 100% | per 100 cards now | doubling buys | target |
|---|---|---|---|---|---|---|---|---|
| reject (AUC) | 13,513 | .9821 | .9846 | .9856 | .9860 | +.0000 | +.0020 | - |
| pixel (AUC) | 12,535 | .9583 | .9605 | .9622 | .9630 | +.0000 | +.0024 | - |
| kind (bal. acc.) | 3,994 | .4528 | .4667 | .4630 | .4724 | +.0004 | +.0085 | - |
| pref (weighted macro F1) | 5,981 | .5353 | .5519 | .5615 | .5652 | +.0005 | +.0153 | - |
| dither (exact) | 810 | .7531 | .7741 | .7959 | .7914 | +.0048 | +.0214 | 1,934 |
| edges | 525 | .6197 | .6387 | .6622 | .6584 | +.0075 | +.0217 | 1,956 |
| outline | 208 | .6891 | .6923 | .7228 | .7163 | +.0144 | +.0166 | 1,501 |
| viewpoint | 264 | .6073 | .6389 | .6439 | .6654 | +.0185 | +.0270 | 2,439 |

Seed spread at 100% is ±.0003 for reject and pixel, ±.0025 for kind, and
±.002-.016 for the SEEN four, so the SEEN curves' 75% -> 100% dips (outline,
dither, edges) are inside their own noise. The four flat rows are the bound:
**doubling reject's 13.5k labels buys .0020 AUC, and doubling pixel art's
12.5k buys .0024**. Kind and pref would each need another 4-6k cards for about
a point.

**Reading.** Every head was already known to be label-limited rather than
vector-limited (§ 14ey). This says which ones: the SEEN four, at 208-810
labels. `/label`'s default deck now serves them first, at these targets, and
the medium, suspects and prefhi decks sit at target 0 (`browse_label.QUEUE`).
Two caveats, and both are about *uniform* labels:

- **Kind's curve is uniform subsampling.** The medium deck's starved-kind
  strata (entry 13) add labels to the rare classes, which is what balanced
  accuracy averages over, and that is not what this curve measures. The same
  goes for any stratified deck: a flat uniform curve does not rule out a
  targeted one.
- **Label noise is invisible here.** A head trained on noisy answers flattens
  at the noise ceiling. The owner has said the medium labels are noisy, so
  entry 100's `medium:again` flip rate decides whether kind's flat line is
  a ceiling of the labels or of the head.

Balanced accuracy for kind reads .472 here against the .56 entry 99 quoted.
This is `multitask`'s shape-family protocol, so it is the number to compare
against on the same folds, not a regression.
