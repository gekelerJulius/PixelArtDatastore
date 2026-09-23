# § 4d. `emb_pixel` must not touch `notpix`: it is worse than chance there (2026-09-02)


`notpix` scores `max(cos to a not-pixel-art phrase) − max(cos to a pixel-art
phrase)` over the same stored vectors, so it is a candidate for the same
migration. It must not be.

| tower | screenshot-vs-sprite AUC | pixelgpt span (`FLOOR`) | mean |
|---|---|---|---|
| siglip2 | **0.6519** | −0.0811 … +0.0492 | −0.0435 |
| `emb_pixel` | **0.4820** | −0.0413 … +0.0916 | +0.0078 |

The base tower reproduces the recorded calibration (−0.092 … +0.049, mean
−0.043, `FLOOR` 0.049), which is the check that this is the same measurement.
On `emb_pixel` the ranking is **below chance**, and the whole
certainly-pixel-art slice drifts positive — i.e. towards "this is a
photograph".

The reason is the training set, and it is not a bug to fix: every pair the
fine-tune saw was pixel art, so the text tower had no reason to keep "a
photograph" apart from "a pixel art sprite" and did not. It bought in-domain
discrimination and spent out-of-domain discrimination to get it.

**The bands hold, which was entry 1b's stated yardstick.** § 1's
overlap-vs-null curve, recomputed on 3,394 rows that carry both a florence2
caption and human text:

| tower | below gate | | | top band | null |
|---|---|---|---|---|---|
| siglip2, gate 0.068 | 0.042 | 0.090 | 0.161 | 0.230 | 0.029 |
| `emb_pixel`, gate 0.109 | 0.077 | 0.132 | 0.223 | 0.385 | 0.029 |

Monotone on both, and 0.109 is where the `emb_pixel` curve leaves the floor —
the same shape that put `GATE` at 0.068. (These absolute overlaps are higher
than § 1's because the population is every row with human text rather than
align's own scored slice; the shape is what transfers.)

**So the rule for adopting `emb_pixel` is per question, not per stage:** use it
where the question is *which pixel art is this* (`align`, `search`, entry 5's
tag scores, `neighbours`) and keep base SigLIP2 where the question is *is this
pixel art at all* (`notpix`). The labels here are a proxy — the hand-labelled
subjects that read as `photo`, `screenshot`, `render`, `scene`, `ui` — so
0.6519 is not a headline number; the comparison between towers is. § 4e
takes that further: those negatives are largely pixel art, so 0.6519 is not a
measurement of the stage at all. Against negatives that really are negatives
the same zero-shot score reaches 0.92-0.95 per class.
