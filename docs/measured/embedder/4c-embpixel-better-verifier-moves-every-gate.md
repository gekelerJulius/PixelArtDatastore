# § 4c. `emb_pixel` is a better verifier, and it moves every gate (2026-09-02)


The vision tower is bit-identical (§ 4b), so `emb_pixel`'s text vectors can be
dotted straight against the 694k stored `emb_image` vectors. That makes the
comparison like-for-like and costs no re-embed.

**Separating a caption that names the subject from one that does not**, on the
809 hand-labelled subjects (AUC of the cosine against `bench.subject_hit`):

| captioner scored | base siglip2 | `emb_pixel` |
|---|---|---|
| florence2 | 0.6469 | **0.7054** |
| qwen3-vl | 0.6525 | **0.6828** |

That is the fine-grained job `align`, `notpix` and `verify-tags` all do, and it
is the number § 1 measured at 0.68-0.76 and entry 1 exists to raise. It rose.

**Every cosine also moves, which is why nothing can be swapped in casually.**
Balanced-accuracy optimum of the same right-vs-wrong split:

| gate | base siglip2 | `emb_pixel` | balanced acc |
|---|---|---|---|
| `ARTIST_GATE` (artist words vs the subject) | **0.0968** | 0.1484 | 0.578 → 0.659 |
| captioner phrase, via florence2 | 0.1200 | 0.1393 | 0.632 → 0.671 |
| captioner phrase, via qwen3-vl | 0.1697 | 0.1508 | 0.637 → 0.655 |

**0.0968 is an independent confirmation of `ARTIST_GATE` = 0.10**, which was
set from the align-score bands in § 2f by a completely different route. On
`emb_pixel` it becomes ~0.148, and the gate gets much sharper (0.578 → 0.659).

**`align.GATE` recalibrated, on its own question.** § 1's split is right-vs-wrong
— the image's own ground-truth caption against another image's from the same
source — not "does it name the subject", and the two optima are not
interchangeable. Re-running that split reproduces § 1 on the base tower, which
is the check that the method is the same one:

| eval set | tower | AUC | balanced-accuracy optimum |
|---|---|---|---|
| pixelgpt | siglip2 | 0.9732 (§ 1: 0.978) | 0.0583 (§ 1: 0.068) |
| pixelgpt | `emb_pixel` | **0.9950** | 0.1183 |
| knownworld | siglip2 | 0.9014 (§ 1: 0.925) | 0.0732 (§ 1: 0.077) |
| knownworld | `emb_pixel` | **0.9238** | 0.1089 |
| hf:lpc-4view | siglip2 | 0.9023 | 0.1849 |
| hf:lpc-4view | `emb_pixel` | **0.9236** | 0.1493 |

Taking the lower of the two original sets, as `GATE` already does, **`GATE` on
`emb_pixel` is 0.109** against 0.068 before. Note which table this comes from:
the subject-naming optima above (0.12-0.17) are a *different* question and were
never a proposal to move `GATE` — that constant answers "is this caption about
this image at all", and only § 1's own right-vs-wrong split can recalibrate it.
That is the split re-run here.

The migration was executed as one commit — `align.MODEL`, `GATE`,
`ARTIST_GATE`, `neighbors.PENDING`'s inlined copy of `GATE`, and a corpus-wide
`pad align --redo` — because half of it is worse than none: a table holding two
towers' cosines cannot be read against one threshold. `notpix` is excluded and
stays on base SigLIP2 (§ 4d).

**Verified after the fact on the cosines actually in the table**, which is what
every consumer reads, rather than on ones recomputed in memory. 694,338 images
rescored at ~360/s (32 min, 2048-phrase batches). The bands reproduce the
prediction to within a rounding step:

| | below gate | | | top band | null |
|---|---|---|---|---|---|
| predicted, recomputed in memory | 0.077 | 0.132 | 0.223 | 0.385 | 0.029 |
| measured, from `align.cos` | 0.077 | 0.133 | 0.223 | 0.385 | 0.029 |

Stored cosines now sit at p5 0.093, median 0.147, p95 0.205. The side effect
worth knowing: **the ungrounded review queue fell from ~127k images to 24,769**
— 0.109 sits lower in the new distribution than 0.068 did in the old one, so
the gate is *looser* in rank terms, at the fifth percentile rather than around
the eighteenth. That is what the calibration asked for on both towers
independently, not a number chosen to shrink the queue, but it means the queue
is now small enough to be read rather than sampled. Nothing has been retired on
this; it changes only what `/?ungrounded=1` shows a human.
