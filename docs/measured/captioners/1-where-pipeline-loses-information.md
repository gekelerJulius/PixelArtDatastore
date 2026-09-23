# § 1. Where the pipeline loses information (2026-09-01)


**`align` works and `GATE` is in the right place.** Content-word overlap
between Florence-2's subject phrase and what a human said about the same image
(its `dataset` caption, or an `artist_text` that itself cleared the gate), 200
images per band, null = the same measure against another image's caption:

| `align.cos` | overlap | null |
|---|---|---|
| ≥ 0.15 | 0.224 | 0.008 |
| 0.10–0.15 | 0.116 | 0.002 |
| 0.068–0.10 | 0.019 | 0.000 |
| below `GATE` | 0.008 | 0.000 |

Monotone across four bands, and 0.068 sits where the curve leaves the floor.

**Where the ensemble fails it fails for lack of information, not hypotheses.**
150 images below `GATE` with a known reference; asking Florence-2 for more
candidates recovers about a tenth of the gap. Lift is over a per-set null,
which is what exposes `<OD>` as short labels matching short references:

| candidates | ms/img | lift over null | word overlap |
|---|---|---|---|
| greedy `<MORE_DETAILED_CAPTION>` (stored) | 145 | 0.014 | 0.011 |
| beams ×5 | 259 | 0.009 | 0.011 |
| sampled ×5 | 217 | 0.037 | 0.024 |
| `<CAPTION>` | 74 | 0.026 | 0.024 |
| `<DETAILED_CAPTION>` | 93 | 0.039 | 0.020 |
| `<OD>` labels | 91 | 0.016 | 0.002 |

Beams are one hypothesis in five costumes — they lift *less* than the single
greedy caption. On the same population wd-tagger scores 0.013 against
Florence-2's 0.011, with only 6.2% of images sharing any content word with the
truth from either. Independent models do not fail identically unless the answer
is not in the pixels. So: no retry loops, no exclusion lists, no fourth
captioner, and `<OD>` is not a proposer. What works on this population is the
artist's own words and the neighbours' artists' words.

**A single tag is a much weaker query than a sentence.** SigLIP2 scoring one
noun against an image: AUC 0.756 over 1,146 attrs facet tags, 0.676 over 31,890
wd-tagger tags, against 0.978 for a whole caption. Per-tag calibration against
a random corpus sample beats the raw cosine only on the long tail (0.767 vs
0.743 for tags on ≤2 images; 0.681 vs 0.676 overall).

**The proposers are not the binding constraint. The verifier is**, and it is
the one model here never adapted to the domain. That is TODO entry 1.
