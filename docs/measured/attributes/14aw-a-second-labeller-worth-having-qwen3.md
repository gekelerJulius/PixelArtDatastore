# § 14aw. A second labeller is worth having and it is not qwen3-vl - but on the two questions it can answer, the stored instrument already beats it (2026-09-07)


§ 14ac ruled qwen3-vl out as *the* labeller on 96 rows. This asks the narrower
question the deck actually raises: is a second answerer - Claude or qwen -
worth running over the human's cards, as a key-expander or as a check? Both
arms saw the same 60 images, blind, and committed all four `facets.ASKED`
answers to a file before the key was opened
(`probes/blind.py`, `blind_qwen.py`, `blind_score.py`).

The draw is two strata, because a uniform sample of the key is 92% "no
dithering" and cannot see a constant classifier: 30 images carrying three or
four answers (the only rows that score `viewpoint`, `outline` and `edges` at
all) and 30 dither-only rows balanced 15/15 on the human's answer. Every rate
below is also given per human class, so the stratification cannot flatter one.

Lenient scoring (`facets.agree`); strict differs only on `viewpoint`.

| attr | n | majority | claude | 95% CI | qwen | 95% CI |
|---|---|---|---|---|---|---|
| `dither` | 60 | 0.700 | **0.950** | [0.861, 0.990] | 0.733 | [0.603, 0.839] |
| `outline` | 30 | 0.633 | **0.767** | [0.577, 0.901] | 0.500 | [0.313, 0.687] |
| `viewpoint` | 30 | 0.400 | 0.567 | [0.374, 0.745] | 0.567 | [0.374, 0.745] |
| `edges` | 17 | 0.824 | 0.824 | [0.566, 0.962] | 0.824 | [0.566, 0.962] |

**§ 14ac's constant reproduces exactly, one day and 30 positives later.** qwen
called `dither` "no dithering" 58 times in 60: 42/42 of the negatives and
**2/17 of the positives**, on a stratum built to be half positive. Claude got
17/17 and 40/42. McNemar over the pair is 15/2, p=0.002 - the one comparison
here that resolves. `outline` is the same shape wearing a distribution: qwen
answers "no outline" into a 19/30-outlined sample and scores 6/19 on the
outlined class, *below* the majority baseline; McNemar 11/3, p=0.057.

**Neither arm declines.** The human used `unclear` 8 times on `viewpoint` (five
of them sheets or turnarounds), once on `dither`, once on `edges`. Claude used
it twice in 137 answered cells, qwen zero times - the same behaviour § 14ab
found in Claude and § 14ac found in qwen, unchanged by a prompt that names the
escape hatch and a schema that lists it. **Claude's whole `viewpoint` deficit is
there: 1/8 on the human's `unclear` and 0/3 on `three-quarter`, against 11/12
on `flat / no projection`.** A second answerer that never says "I cannot tell"
cannot expand the key on the rows the key is hardest on.

**And the instrument already on the corpus beats both arms where they are
good.** Same 60 cards:

| instrument | on these cards | claude | qwen |
|---|---|---|---|
| `stats.dither >= 0.02` | 0.966 (recall 0.941, 1 false positive in 42) | 0.966 | 0.729 |
| `outline` probe (§ 14af, cov 0.60) | 19/21 = 0.905 [0.696, 0.988] on the 21 it answers | 23/30 | 15/30 |

AUC of the free `dither` score on the same rows is **0.938**. Read the
comparison as paired and not as a corpus rate - these cards come from a deck
that is itself stratified on the score - but paired is what the decision needs:
on `dither` a 0.145s/image arithmetic column matches a VLM read of the picture,
and on `outline` a logistic regression over stored vectors beats one.

**Claude's two `dither` misses are both false positives on texture**, and both
have a measured score of ~0.001: an opengameart nugget whose cluster shading was
read as stipple, and an lpc sprite whose speckled hair was read as a checker.
That is the § 14ab error with the sign flipped - the same boundary, missed in
the other direction - and it is exactly what `RULES` warns about ("ordinary
texture and noise are not dithering"). The human and the score agree against
the model on both.

**What this buys.** Not a labelling pass: at 0.950 on `dither` Claude is at
inter-annotator agreement (0.86, § 14ab) but has no throughput story, and the
column it would fill is already filled better and for free. The use that
survives is the **check**: 60 cards is one bulk read, it disagreed with the key
on 3 cells, and all three were the model's error rather than the key's -
which is itself the result, because a key that survives a blind second
annotator at 137/137 minus the model's own known failure mode is a key
worth building probes on. qwen is not that check on any attribute: at 2/17 on
the class it is being asked about, a disagreement carries no information.

Throughput, for the record: qwen ran 60 images in 17.8s = **202 img/min** at
`PARALLEL = 6`, so a corpus pass is 85.6h - unchanged from § 14ac and still
moot at this accuracy.

Repro (the qwen arm needs the card):

```bash
env PYTHONPATH=$PWD .venv/bin/python probes/blind.py
systemctl --user stop pad-pipeline.scope
env PYTHONPATH=$PWD .venv/bin/python probes/blind_qwen.py && ./run-all.sh
env PYTHONPATH=$PWD .venv/bin/python probes/blind_score.py
```
