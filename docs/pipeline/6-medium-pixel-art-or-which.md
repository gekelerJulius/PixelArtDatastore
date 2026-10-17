# 6. `medium` — pixel art, or which kind of not


`pad/medium.py`: a LightGBM over the prompt list's 122 cosines plus the vector
gives P(pixel art), and a multinomial logistic names the `attrs.MEDIA` kind -
the conditioning tag generation.md's anneal wants. r/PixelArt held out whole,
0.828 zero-shot -> 0.948 (§ 4f). Two `image_facts` rows per image,
`medium:pixel` and `medium:kind`, plus `images.pix_conf`, the scalar
`pipeline.GATE` reads.

**`notpix` was a stage here and is folded into this one** (2026-09-14, § 14de).
Its score is `max(cos to a not-pixel-art phrase) − max(cos to a pixel-art
phrase)` over the same stored vectors, and `prompts()` opens with exactly those
two lists, so `medium.notpix_of` is the same arithmetic on the same floats:
1.2e-07 apart over 3,000 rows. `medium.score` writes `image_stats.notpix` in the
chunk it already had the number in, the column keeps its own scale (five
readers are calibrated on it - `notpix.FLOOR`, the attrs deck's gate,
`/label?q=notpix`'s order, dither's stipple footprint and generation.md), and
`pad notpix` stays a command for a store with no round to score with.

That merge found the column stale on 28.5% of rows, by up to 0.064 - more than
`notpix.FLOOR` - because `emb_image` was re-embedded as one encoder (§ 14l) and
nothing clears a column whose pending set is `notpix IS NULL`. **The general
rule it cost: a pass that rewrites a stored input must clear every column
computed from it in the same edit**, the way `clean` clears `measured_at`, `aligned_at`
and the edge cosines. Repaired by `pad notpix --redo`, and by every future round.

`medium` is still a ranking, not a verdict, and nothing is retired for it:
`/label?q=notpix` and `/label?q=medium` ask a person what the worst-scoring
images *are* and write `images.human_medium`, which the gate reads as a fact (and `attrs` did)
(entry 13, closed: docs/measured/bookkeeping.md § 14iv).

The stage only scores what arrived since the last round, with the round frozen
in `<store>/medium_models/`, so no tower loads. Rounds are dealt by
`pad medium --round`, which `/label?q=medium` launches when its deck is
answered out: fit on every `human_medium` / `is_pixel_art` / suspects keep and
`p`, rescore the corpus, deal cards where either head is unsure, per kind still
under 100 answers, and uniform. The query gates on some round having scored,
so a store without one pends nothing.
