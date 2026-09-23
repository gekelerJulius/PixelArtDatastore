# § 14af. Accuracy was the wrong yardstick: the probes ship as abstaining columns (2026-09-06)


§ 14ad and § 14ae both scored a probe the way a benchmark does - one number, all
rows, forced answer - and concluded `outline` tops out at 0.72-0.75 and
`viewpoint` is undecided. **Both conclusions were an artefact of the yardstick.**
`facets.py`'s own docstring says the consumer is "generator conditioning first,
search second", and a conditioning token has an option a benchmark does not
score: **leave it off**. The alternative to a wrong `outline` token is no
`outline` token, not a coin flip, so what decides whether a column ships is
precision at a coverage - and neither is readable off an accuracy.

**First, the fits were unregularised in disguise.** Every number in § 14ad and
§ 14ae used sklearn's default `C=1.0` at d=1152 against n=92, and nobody checked
it. Sweeping C:

| C | `outline`/naflex acc | top-50% precision | mean confidence |
|---|---|---|---|
| 0.003 | 0.717 | 0.804 | 0.692 |
| 0.03 | **0.772** | 0.826 | 0.805 |
| 0.3 | 0.761 | 0.761 | 0.868 |
| 1.0 (what was reported) | 0.750 | 0.761 | 0.887 |

The accuracy moves 2 points, which is nothing. **The calibration moves the
result**: at `C=1.0` the probe's mean confidence is 0.887 and its top-50%
precision equals its accuracy - the confidence carries no information, so
abstention buys nothing, and a first pass at precision-vs-coverage came back
flat at ~0.75 from 100% coverage down to 20%. Regularised, confidence starts
ranking. **An over-confident probe looks exactly like a probe with no headroom.**

**Nested, so the C is not chosen on the folds it is reported on** (inner
GridSearchCV on the training folds only, outer grouped 5-fold, n=92/69):

| attribute / features | acc (cov 1.00) | prec @ cov 0.75 | prec @ cov 0.50 | rows at 0.50 |
|---|---|---|---|---|
| `outline` / siglip2 | 0.707 | 0.797 [0.683, 0.884] | **0.891 [0.764, 0.964]** | 422,662 |
| `outline` / naflex | 0.728 | 0.783 [0.667, 0.873] | 0.804 [0.661, 0.906] | 422,662 |
| `viewpoint` / naflex | 0.696 | **0.808 [0.675, 0.904]** | 0.824 [0.655, 0.932] | 416,536 |
| `viewpoint` / siglip2 | 0.696 | 0.769 [0.632, 0.875] | 0.853 [0.689, 0.950] | 416,536 |

**`viewpoint` is the reversal.** At full coverage it is 0.696 against a 0.638
majority, McNemar 5/1 **p=0.219** - the number that had it filed as "undecided,
needs double the labels". At three-quarter coverage it is **0.808 precise**, and
its 25% band is 0.941. It was never undecided; it was being asked to answer 30%
of rows it should decline, which is the same failure the human answerer avoids
by pressing `unclear` and qwen3-vl never did (§ 14ac).

**The bar is inter-annotator agreement, not 1.0.** § 14ab's blind trial is the
only measurement of what the key itself is worth: two answerers agreed on
**76% of cells pooled, 86% off the contact sheets**. A probe cannot be asked to
beat its own labels, so 0.86 is the ceiling and `outline`/siglip2 at 0.891 on
422k rows is *at* it, inside CI. The per-attribute blind splits (`outline`
15/20, `viewpoint` 9/20) are n=20 and +-0.19, so the pooled figure is the one to
quote.

**What this does not establish.** The coverage thresholds are read off 92 and 69
rows, so the 0.50-coverage precision CIs are 20 points wide and the operating
point is a shape, not a setting; and a threshold picked on the key is a threshold
fitted on 92 images, which has to be re-measured on the corpus's own confidence
distribution before a pass writes 422k rows. The finding is that the headroom
exists, not where exactly to cut.

Repro:

```bash
env PYTHONPATH=$PWD .venv/bin/python probes/probe_c.py outline naflex siglip2
env PYTHONPATH=$PWD .venv/bin/python probes/probe_nested.py outline viewpoint
```
