# § 14ac. qwen3-vl cannot answer the attribute questions: three columns, none above baseline (2026-09-06)


Entry 30's whole hope was that the VLM already on the card could label the
corpus and make the answer key a formality. It cannot. All 96 labelled images,
one request each carrying all three live questions with `RULES` disambiguations
and a JSON-schema enum, temperature 0, thinking off:

| attr | n | majority | qwen lenient | 95% CI | n (human decided) | majority | qwen lenient | 95% CI |
|---|---|---|---|---|---|---|---|---|
| viewpoint | 94 | 0.436 | 0.532 | [0.426, 0.636] | 65 | 0.631 | **0.754** | [0.631, 0.852] |
| outline    | 92 | 0.511 | 0.554 | [0.447, 0.658] | 85 | 0.553 | 0.600 | [0.488, 0.705] |
| dither     | 90 | 0.844 | 0.844 | [0.753, 0.912] | 85 | 0.894 | 0.894 | [0.808, 0.950] |

Every confidence interval contains its own majority baseline - `viewpoint`'s
lower bound *is* the baseline, to three decimals. Scoring is lenient
(`facets.agree`, so flat/side-view and three-quarter/isometric do not count
against it); strict is lower everywhere.

**`dither` is the clean kill: the model answered "no dithering" 90 times out of
90.** Not "mostly" - the answer distribution has one entry. It scores exactly
the majority rate because it *is* the majority classifier, and it misses all 9
dithered images. The 2x2 checker of § 14ab is AUC 0.785 on the same 90 rows,
which is not much, but it is not zero, and a constant is.

The other two are the same failure wearing a distribution. `viewpoint` is
"flat / no projection" 74 times in 94 (the human says it 41 times); `outline`
is "no outline" 66 in 92 against the human's 38, on a column the human splits
almost evenly. The apparent 0.754 on decided viewpoints is what answering
"flat" into a 63%-flat subset buys.

**And it never declines: 1 `unclear` in 94, 0 in 92, 0 in 90, against the
human's 29 / 7 / 5.** That is the same behaviour the blind trial found in
Claude and worse - and it is not a prompt bug: the prompt names `unclear`, the
schema lists it, and there is a paragraph telling the model to use it for a
contact sheet or a too-small subject. A forced answer is what a model does when
it has nothing, which is `attrs`' original 98%-"not applicable" over again
(§ 14ab). The 29 images the human could not settle are exactly the ones a
labelling pass most needs to hear "unclear" about.

Throughput is moot at this accuracy but was measured anyway: **96 images in
30.3s = 190 img/min at `PARALLEL = 6`**, so a corpus pass is 74h. That is the
rate to beat if a later model version passes the accuracy gate - and it is a
gate cleared for 30 seconds of card, before any column, migration or pass was
booked.

**What this does not rule out.** One request carried all three questions; per
question would be 3x the cost and might separate them. Bigger images (`LLM_MAX_PX`
is 768, and pixel art is upscaled with NEAREST into it) and few-shot examples
from the key are both untried. None of them are worth doing before the key is
bigger: at n=90 an improvement has to be ~15 points to clear the CI, and
nothing here is close enough to make that plausible.

Repro:

```bash
env PYTHONPATH=$PWD .venv/bin/python probes/qwenattrs.py /tmp/qwen.json
```
