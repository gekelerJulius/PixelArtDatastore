# § 2c. A ruler with the right units, and it reverses the ranking (2026-09-02)


§ 2b said the eval set could not resolve the differences it was used for. Both
of its faults are now fixed, and the answer changed sign.

**The labels.** 560 images, 40 from each of the 14 sources with more than 200,
drawn by a deterministic hash so the sample is reproducible, upscaled
nearest-neighbour onto mid-grey and montaged 25 to a sheet. Each subject was
written by *looking at the image*, in the vocabulary a captioner would use, and
stored as `captions.model='gt-opus'`. **31 of the 560 had no determinable
subject** and carry no row: abstention is a label too.

The set later grew to **826** with a second, targeted draw of small sprites
(§ 2d). The totals in this section are the uniform draw alone, because they are
a per-source measurement and the second draw is deliberately not uniform.

**It keeps growing, so every section here names the n it was scored on rather
than referring to "the opus set" as a fixed thing** - 529, 809, 826, 860 and
866 all appear in this file and all are the same ruler at different lengths.
The current length is one query: `SELECT count(*) FROM captions WHERE
model='gt-opus' AND text<>''` (866 on 2026-09-05). Two arms are comparable only
when scored on the same draw.

This is the first eval set here whose labels are what a captioner is asked to
produce. `gt:knownworld` labels with the filename — `stall`, `crop`, `hide`,
`quest` — which are correct names for game assets and things no captioner will
ever say; pixelgpt labels with the prompt the sprite was *generated from*.

**The judge.** `bench.subject_hit`: does the caption contain a content word of
the label, plurals tolerated, colour and meta nouns (`icon`, `scene`, `game`)
stripped from both. No model, no cosine, and inspectable one row at a time.
What it replaces is a nearest-neighbour match in Qwen3-Embedding-0.6B's space
(`embed.texts`) — not, as § 2b first said, SigLIP2's text tower.

**The length control matters more than the judge.** Unbudgeted, florence2 and
qwen3-vl tie at 0.480 and 0.478 — but florence2 spends 89 words per caption and
qwen3-vl 22, and a long enough caption names the subject by accident. Scoring
only the first 12 words of each (`bench.BUDGET`) is what separates them.

513 labels with a subject, bootstrapped over images, 4000 resamples:

| captioner | subj@12 | 95% CI | words |
|---|---|---|---|
| **qwen3-vl** | **0.452** | [0.411, 0.495] | 22 |
| joycaption | 0.370 | [0.329, 0.413] | 24 |
| florence2 (96% of the corpus) | 0.322 | [0.281, 0.363] | 89 |
| wd-tagger | 0.166 | [0.135, 0.197] | 30 |

Every gap clears the floor: 2σ is **0.041**, against 0.057 on the old set, and
qwen3-vl − florence2 is **+0.131, CI [+0.086, +0.177]**. The old bench had this
as −0.007. It is the same direction as the blind human read (11/20 against
7/20), which is the point: the ruler and the human now agree.

**Per source, and this is where it stops being a captioner story:**

| source | n | qwen3-vl | florence2 | I could not label |
|---|---|---|---|---|
| freepixel | 40 | 0.75 | 0.65 | 0% |
| searx:things | 39 | 0.72 | 0.64 | 2% |
| reddit:PixelArt | 36 | 0.61 | 0.39 | 5% |
| hf:lpc-4view | 40 | **0.80** | 0.38 | 0% |
| pxart | 40 | **0.45** | 0.17 | 0% |
| searx:pixel art | 35 | 0.40 | 0.23 | 2% |
| reddit:PixelArtNSFW | 38 | 0.39 | 0.42 | 2% |
| reddit:gamedevscreens | 39 | 0.36 | 0.18 | 0% |
| reddit:AnimatedPixelArt | 38 | 0.34 | 0.26 | 5% |
| itch | 31 | 0.29 | 0.23 | 15% |
| pixelgpt | 40 | 0.28 | 0.30 | 0% |
| sprites-5class | 40 | 0.25 | 0.23 | 0% |
| **hf:opengameart** | **24** | **0.08** | **0.04** | **40%** |

`hf:opengameart` is 38% of the corpus and **nothing can caption it**. Two in
five of the sampled images have no subject a strong vision model can see at
128px — they are fragments, near-empty tiles and sheets of 240 tiny things —
and on the three in five that do, every captioner scores under 0.10. TODO
entry 11 blamed the *text* on that slice; the images are the problem, and
generating captions for them (entry 7) would generate 264k wrong ones.

The other end of the table is the argument for switching: `hf:lpc-4view`
(56,581 images, absent from the fine-tune pairs entirely) goes 0.38 → 0.80, and
`pxart` 0.17 → 0.45.

**Honest limits.** Spot-checking 20 verdicts against a human read gives 17/20,
not the ≥19/20 the TODO entry set. All three disagreements are label wording or
the budget, not judge logic — `weapon icons` scored a miss against "four
pixel-art swords", and a caption that named `anime` at word 16 was cut off by
the 12-word budget — and they cost every model the same, so the ranking holds
where the absolute level should not be quoted to three digits. The labels are
one person's reading, taken from a 128px montage cell, and the abstention rate
is that person's threshold rather than an objective one.
