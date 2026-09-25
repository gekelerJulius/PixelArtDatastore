## 14eu. The live corpus by taste class, and the prior today's gates leave

`probes/pref_classes.py 0.003`, 2026-09-25, on the card with the pipeline
stopped. 6,515 `pref` cards (1: 1,005, 2: 866, 3: 811, 4: 1,697, 5: 1,329,
notpix: 807) on SigLIP2 plus medium's prompt cosines, out of fold by variant
family (GroupKFold 5). Two fits, both inverse-frequency weighted so the deck's
counts are not a prior (§ 14em: `prefhi` over-deals 4s and 5s):

* weighted ridge on 1-5, rounded - what `pad/pref.py` deploys (§ 14el);
* multinomial logistic regression, `class_weight='balanced'`, six classes
  with notpix as the sixth. C = 0.003 won a sweep of 0.001-0.03 on macro F1.

**The prior.** The only unbiased draw is the uniform `pref` deck answered
before the `prefhi` cut (2,225 cards, 09-17..22). But it was drawn before
medium's retirement (09-22, P(pixel art) < 0.5) and the v4 reject gate
(09-23) ran over the corpus, so its raw mix - 27% 1s, 21% notpix - describes
a corpus that no longer exists. What each gate would have kept of it, v4 out
of fold from `gate_five.npz`:

| class | medium keeps | v4 keeps | both |
|---|---|---|---|
| 1 | 0.89 | **0.17** | 0.17 |
| 2 | 0.96 | 0.77 | 0.76 |
| 3 | 0.97 | 0.89 | 0.88 |
| 4 | 0.96 | 0.96 | 0.94 |
| 5 | 1.00 | 1.00 | 1.00 |
| notpix | **0.33** | 0.32 | 0.19 |

So a card counts toward the prior only if both would keep it (`kept()`):
**1,069 cards**, mix 1: 0.050, 2: 0.352, 3: 0.332, 4: 0.149, 5: 0.038,
notpix: 0.080 (95% binomial half-widths 1.3 / 2.9 / 2.8 / 2.1 / 1.1 / 1.6 pts).

**Scores on those 1,069, out of fold:**

| model | MAE | macro F1 | 1 | 2 | 3 | 4 | 5 | notpix |
|---|---|---|---|---|---|---|---|---|
| weighted ridge | 0.627 | 0.315 | 0.145 | 0.579 | 0.493 | 0.179 | 0.178 | - |
| balanced logit | 0.677 | **0.343** | 0.222 | 0.398 | 0.463 | 0.248 | 0.367 | 0.363 |
| logit x prior | 0.643 | 0.249 | 0.100 | 0.465 | 0.467 | 0.140 | 0.136 | 0.185 |

Pooled over all 6,515: ridge MAE 0.496 / macro F1 0.569, logit 0.437 /
**0.583**. The gated subset is harder than the ungated one (0.459) because the
gates took the easy 1s and notpix.

**The corpus, 4,911,472 live images:**

| class | uniform cards past the gates | logit mean | **bias-corrected** | logit x prior mean |
|---|---|---|---|---|
| 1 | 5.0% | 13.1% | **5.9%** (289k) | 3.7% |
| 2 | 35.2% | 29.3% | **37.3%** | 40.3% |
| 3 | 33.2% | 33.0% | **31.0%** | 41.7% |
| 4 | 14.9% | 11.3% | **13.5%** (661k) | 8.1% |
| 5 | 3.8% | 1.8% | **2.7%** (134k) | 0.5% |
| notpix | 8.0% | 11.5% | **9.6%** | 5.6% |

*Bias-corrected* is the corpus mean posterior scaled per class by (true share
/ out-of-fold mean posterior) on the 1,069 cards, renormalised. The prior
shift (posterior x prior) is the textbook fix and fails its own check: on the
1,069 its mean puts 0.7% on the 5s (truth 3.8%), 9.2% on the 4s (14.9%), 3.0%
on the 1s (5.0%) - it crushes the edges, the classes the head separates least.
Argmax is worse (5s 0.3%). Saerens EM and adjusted classify-and-count failed
the same check earlier and are in the probe's docstring.

**Reading.** The gated cards and the bias-corrected model agree within ~2 pts
on every class, from two independent routes (one is 1,069 answers, the other
4.9M posteriors), so the corpus is about **1: 5-6%, 2: 35-37%, 3: 31-33%, 4:
13-15%, 5: 3-4%, notpix: 8-10%**. Their agreement is also the only evidence
that arrivals after 09-22 carry the old deck's mix; it is not proof.

**What it cannot see.** 301 of the 605 pre-cut 1s have neither a gate p nor a
medium score (retired before either ran) and sit out, so the 1s' 17% survival
is read off the other half. Medium's P is in-sample on the notpix cards -
`pref:notpix` verdicts are its labels - so notpix's keep, and share, are if
anything low. Duplicate retirement is ignored (small, not class-bound). The
5s are 37 cards: their share is the noisiest number here. A fresh uniform
deck over today's live corpus would replace the whole survival argument with a
direct count; a few hundred cards gives the 1s and 5s +-2 pts.
