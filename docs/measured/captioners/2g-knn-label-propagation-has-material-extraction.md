# § 2g. kNN label propagation has the material; the extraction is the problem (2026-09-02)


Entry 4 wants `neighbours` promoted from a 1.7% last resort. What is actually
available, measured on the 809 hand-labelled subjects with the stored
`emb_image` vectors (k nearest, self excluded, `FLOOR` 0.15):

| | k=1 | k=4 | k=16 |
|---|---|---|---|
| has any neighbour with human text | 0.89 | 0.89 | 0.89 |
| **has one whose text names the subject** | 0.200 | 0.324 | **0.449** |
| has `QUORUM`=3 of them naming it | 0.000 | 0.069 | 0.222 |

**0.449 is above every captioner** (qwen3-vl 0.389 on the same rows). The
material is there, and 89% of images have a neighbour who wrote something.

**But a naive vote does not get it out.** Taking the content words that ≥q
neighbour texts share, with no model at all:

| quorum | fires on | right when it fires | recall |
|---|---|---|---|
| 2 | 0.768 | 0.306 [0.269, 0.341] | 0.235 |
| 3 | 0.600 | 0.315 [0.276, 0.355] | 0.189 |
| 4 | 0.434 | 0.348 [0.296, 0.396] | 0.151 |
| 5 | 0.315 | 0.412 [0.349, 0.475] | 0.130 |

Precision climbs with the quorum and recall falls, and nowhere does the product
beat just captioning the image. So the LLM call in `neighbours.keywords` is not
the overhead — it is the part doing the work, and any cheaper extraction has to
be measured against 0.449, not against zero.

The vote also surfaced a bug: its top words included `title`, `alt` and
`description`, because `focus()` returns short text verbatim and `raw_text()`
had labelled it. 5,782 rows read `title: Pixel Art - Sky TV`. Same bug as
entry 10, every other source; `attrs.unlabel` fixes it and the rows are healed.

Caveat: this is `emb_image`, the base SigLIP2 tower, and a `--freeze-image`
fine-tune does not move it. The ceiling is measured against the neighbours we
have, not the ones a better image tower would find.
