# § 14bn. 241 more `edges` answers: the probe is reading provenance, and the corpus is soft (2026-09-08)


One labelling session took the key from 330 to **571 answers (528 decided)** -
the first sitting with `hf:lpc-4view` out of the deck (§ 14bm), so the draw
spent itself on r/PixelArt and opengameart instead. Four things fell out, and
the first one changes what entry 4 is for.

**The probe is a source lookup with extra steps.** `probes/edges_v3.py`, new
block at the bottom:

| | acc |
|---|---|
| majority class (`hard pixels`) | 0.392 |
| `images.source` alone, leave-one-out majority | **0.574** |
| siglip2 + tags, 5-fold grouped | 0.634 [0.592, 0.676] |

Six points over a column we already have. Split by source, the six points are
in the wrong place:

| source | corpus | n | probe | within-source majority |
|---|---|---|---|---|
| `reddit:PixelArt` | 253,139 | 241 | **0.440** | **0.568** |
| `hf:opengameart` | 412,710 | 140 | 0.907 | 0.564 |
| `hf:lpc-4view` | 248,798 | 44 | 1.000 | 1.000 |
| `freepixel` | 14,703 | 20 | 0.400 | 0.500 |

**Inside the one big source whose answer is not nearly a constant, the probe is
worse than saying `hard pixels`.** It wins on opengameart, and it is free on
LPC, which § 14bm settles with a lookup. The precision-at-coverage row entry 4
is scored on says the same thing once the slice is broken out: at cov 0.20 the
confident 105 are 54 opengameart and 21 r/PixelArt, against a key that is 27%
and 46% of those. **The yardstick was measuring deck composition**, which is
§ 14au's lesson for the third time and the first time it has hit a shipping
decision.

**So the bar moves.** Entry 4 asked for precision 0.86 (lower bound) at cov
0.40; the pooled read is now 0.844 [0.790, 0.888], and no number of labels
fixes a *point estimate* below the bar. The replacement is the within-source
one: beat 0.568 inside r/PixelArt, where 253,139 images and all of the real
variance are.

**The corpus is soft-shaded and the deck says it is not.** Pooled, the key
reads 0.392 `hard pixels` / 0.218 `anti-aliased` / 0.390 `soft shading only`.
Reweighting each source's own rate by its corpus share (99.8% of the corpus has
>= 5 labels now, so this is the § 14au correction with real coverage):

| | pooled | source-weighted |
|---|---|---|
| `hard pixels` | 0.392 | **0.228** |
| `anti-aliased` | 0.218 | **0.223** |
| `soft shading only` | 0.390 | **0.549** |

Any baseline quoted for `edges` corpus-wide is 0.549, not 0.392. A probe that
answers `soft shading only` everywhere beats the one we have (0.634) on the
corpus, and loses to it on the deck.

**"All of opengameart is soft shading only" is false, and the true version is
worth less.** 140 decided answers: 79 `soft shading only`, 53 `anti-aliased`,
8 `hard pixels`.

* as `soft shading only`: 0.564, lb 0.49 against a 0.390 corpus rate - does not
  settle anything.
* as **not `hard pixels`**: 132/140 = **0.943, lb 0.90** against 0.608. That one
  clears, and it is the claim the group actually supports.

The 53 `anti-aliased` are not a wandering boundary between sittings, which was
the first suspicion: they are a different population. The 09-08 early cards are
`andi`, `Amon` and `Carlos Alface` (median `stats.aa` 0.37-0.41, `ramp` 0.34)
and split 52/52 soft/anti-aliased; the evening cards are LPC-derived sheets by
other authors (median `aa` **0.0121**, `ramp` 0.0010) and went 27 of 34 soft. A
30x gap in the instrument between two batches of one source is a mixture, not
drift - and `groupprop` finds the seams: `andi` 39/39, `Amon` 28/28 and
`Carlos Alface` 19/19 never `hard pixels`, over 730 images between them.

**The next settled group is `pixelgpt`**: 9 of 9 `hard pixels`, lb 0.72 against
0.392, over 19,964 images. It clears already; ~20 more cards would take it to
29/29 and lb 0.90, which is what `hf:lpc-4view` has. `pixel_scale = x5` is
11/11 (13,135 images) and is probably the same fact - a nearest-neighbour
upscale cannot have in-between tones.
