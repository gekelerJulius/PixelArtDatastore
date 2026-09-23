# § 14p. The negative control, as a harness: the incumbent was under-reported by a quarter (2026-09-05)


Entry 25 built. `pad verify <scorers> -n N [--set opus|tags]` scores the tag an
image carries and a tag stolen from another image, and takes the AUC over the
two populations. No human label enters it, so ranking a verifier costs minutes
instead of a labelling session; `pad/verify.py` holds the draw, the scorers and
the arithmetic, and `probes/sam3probe.py` is now one instrument in it rather than
the whole experiment.

**Yardstick met:** the harness returns **0.6967** for SAM3's presence head on
the `opus` draw at seed 0 — § 14n's number to four places, because it replays
that run's stored scores against the same triples.

| scorer | AUC (opus, n=200) | 95% CI | dec | acc |
|---|---|---|---|---|
| `cosine` (pixel tower) | **0.9348** | [0.909, 0.956] | 1.000 | 0.965 |
| `cosine:siglip2` | 0.9251 | [0.897, 0.947] | 1.000 | 0.950 |
| `agree` (4 instruments) | 0.7108 | [0.675, 0.748] | 0.475 | 0.947 |
| `sam3` (presence) | 0.6967 | [0.651, 0.743] | 1.000 | 0.715 |
| `agree:qwen3-vl` | 0.6625 | [0.627, 0.698] | 0.375 | 0.933 |
| `agree:florence2` | 0.6500 | [0.615, 0.685] | 0.330 | 0.955 |
| `agree:dataset` | 0.5400 | [0.520, 0.562] | 0.100 | 0.900 |
| `agree:source` | 0.5025 | [0.500, 0.507] | 0.005 | 1.000 |

`dec` is the fraction of pairs the scorer separates at all and `acc` its
accuracy on those. Both are needed: a scorer silent on most rows and a scorer
wrong on most rows both land at AUC 0.5, and they are opposite problems.

**§ 14n compared SAM3 against the wrong number.** "The cosine is 0.68-0.76" is
§ 5's fine-grain figure from another setup; measured *on these rows* the
incumbent is **0.9348**, and the fine-tune is not the reason — base SigLIP2 is
0.9251, so this is not the `pixel` tower scoring its own training captions.
SAM3 does not sit inside the incumbent's band, it loses to it by 0.24, and it
is the only instrument here that answers every row and is right on just 0.715
of the ones it separates. The conclusion of § 14n hardens; the comparison it
made was too generous.

**The absolute numbers belong to this control, not to the problem.** A noun
stolen from another image is an easy negative — nothing here says the cosine
rejects a *plausible* wrong tag. The ranking is what transfers.

### The same table on the population a verifier will actually run on

`--set tags` draws one tag per image from wd-tagger's own output: 845,423 rows
rather than 866, and "true" means "the tagger wrote it", not "it is correct".

| scorer | AUC (tags, n=1000) | 95% CI | dec | acc |
|---|---|---|---|---|
| `cosine` | **0.6170** | [0.598, 0.636] | 1.000 | 0.631 |
| `agree` | 0.5587 | [0.540, 0.577] | 0.412 | 0.638 |
| `agree:florence2` | 0.5525 | [0.534, 0.571] | 0.395 | 0.633 |
| `agree:qwen3-vl` | 0.5130 | [0.507, 0.519] | **0.038** | **0.842** |
| `agree:dataset` | 0.5025 | [0.498, 0.507] | 0.021 | 0.619 |
| `agree:source` | 0.4995 | [0.497, 0.501] | 0.003 | 0.333 |

Everything collapses, and two of the three reasons are the control rather than
the verifiers: roughly half of wd-tagger's tags are wrong (entry 12), so the
"true" population is half negatives; a stolen booru tag (`no humans`, `simple
background`, `focus`) is often true of the thief's image too. The third reason
is real and is the ceiling this cluster is arguing about: at cos AUC 0.617 the
incumbent cannot police this tag stream.

**`agree:qwen3-vl` is the number to build on.** It speaks on 3.8% of pairs and
is right on **0.842** of them — the highest accuracy of any instrument
measured, on either draw, and its coverage is low only because qwen3-vl has
captioned 290,698 of 845,414 images and entry 0 is still running. A feature
that is silent 96% of the time and near-certain otherwise is exactly what a
logistic regression wants and exactly what a single-verifier threshold cannot
use, which is entry 5's case restated as a measurement.

**`source` tags are not an instrument.** They separate 0.3% of pairs and lose
the ones they separate. 1,907,570 rows of scrape metadata, and as a vote on
what is *in* the picture they are worth nothing — entry 24 counted four
independent opinions and there are three.

### The family vote is the best single feature on the real tags, and stacking naively loses

Entry 27, measured on the same harness the same afternoon. `verify.family`
asks whether an image's *recolour siblings* carry the tag too — `variants.group`
has already proved which images are the same artwork in another palette, and
each sibling's own wd-tagger row is an opinion nobody consulted. The image
itself is excluded from its family, or the true tag would score 1.0 by
construction.

| scorer | AUC on the 456 pairs `family` can speak for | dec | acc |
|---|---|---|---|
| `family` | **0.7779** | 0.831 | 0.823 |
| `cosine` | 0.6310 | 1.000 | 0.660 |
| `agree` | 0.5647 | 0.340 | 0.690 |

Pooled over all 1,000 it is 0.7624 at 43.8% coverage — the only feature that
clears 0.7 on the population a verifier would actually police, and it costs one
scan of `images` (41s for 1,000 pairs, all of it CPU).

**The caveat is not small.** A recolour is near-identical input, so a tag wrong
on one member is likely wrong on its sibling: this measures the tagger's
consistency as much as the tag's truth, and it is the *least* independent
feature in the cluster. It says a tag is out of family, not that it is false.

**An unweighted rank-sum of the three is worse than `family` alone**: 0.7385
for `family+cosine`, 0.6236 with `agree` added, against 0.7779. Two reasons,
both of which are instructions for entry 5. The features are far from equal and
an equal weight is the wrong prior — that is what the regression is for. And
silence is not a low score: `agree` is a tie on 66% of these pairs, and
substituting a floor for those NaNs actively misranks them. "Did this
instrument speak" has to enter the model as its own term.
