# § 13. The duplicate cosine cannot tell a recolour from a copy (2026-09-03)


`dupes.VETO` was set at 0.99 by eye, against the fact that 99.4% of sha256
pairs sit at 0.995 and above. `pad dupes --apply` has retired **508,922
images** against it. The question nobody had asked is what those were.

Classified over the 3,000 strongest surviving dhash pairs (`cos > 0.98`), by
the exact tests in `variants.py`:

| what the pair is | share | cos p50 | cos p10 |
|---|---|---|---|
| copy — the same pixels | 10% | 0.98980 | 0.98964 |
| **recolour** — same drawing, different palette | 39% | 0.98980 | 0.98964 |
| frame / pose — same palette, shape moved | 18% | 0.98980 | 0.98964 |
| a different sprite from the same pack | 32% | 0.98980 | 0.98964 |

**The cosine is identical to five decimal places across all four.** No value of
`VETO` separates them; moving it changes how many pairs are cut, never which
kind. SigLIP2 is answering "is this the same sort of picture", which they all
are. 100% of these pairs share a source and 64-77% share an author: the band is
asset packs, not scrapes colliding.

**Two of the four have an exact test, and it is the definition rather than a
proxy.** A recolour is a map from A's palette to B's carrying every pixel of A
onto B. The injective case needs no pair at all: replace each pixel by the rank
of its colour in *first appearance* order and the bijection cancels, so equal
index-image hashes are the equivalence class and one `GROUP BY` finds every
recolour family in the corpus — including families no perceptual hash ever
proposed. Sorted order does not work; a bijection does not preserve the
ordering of the colour values themselves.

That decides **49%** of the band (45% bijections, another 4% recolours that
merge two shades and so are a function but not a bijection, which only the
pairwise `relation()` can see). An integer upscale is undone exactly by taking
every nth pixel, which matters because "the same sprite at 1x and 4x" is the
commonest reason a pair has two canvases here.

**The other half has no test and no threshold either.** Among pairs that
genuinely moved, the fraction of pixels differing decays smoothly from 0 to 1
with no valley to cut at — p50 0.039, p90 0.141, and a thin tail to 0.95 —
because 2% of pixels is a different hairstyle and 80% is both a walk cycle and
a different character. The silhouette barely moves at all (p50 0.003), so most
of them are interior edits rather than poses. Those go to `/pairs` for a person
to name, and the tally there is a confusion matrix against the exact test
rather than a precision number.

**Cost.** One signature is 1.0 ms an image over 6 workers, so the corpus is
about 90 minutes of CPU and nothing else; the pairwise test is two file reads.
Neither needs the card.

**Changed:** `pad variants` and `pad variants --audit`, `/pairs`,
`pair_verdicts`, and `images.pix_sha` / `shape_sha` / `variant_id`. Not
changed: `VETO`, which stays where it is until the labels say otherwise, and
nothing new is retired. A recolour is a second (image, facets) pair with a
different answer to the colour half of what `attrs` conditions on, and the best
positive pair entry 1's embedder fine-tune will get. Retiring one is one stage
deleting another stage's training data; the over-weighting it causes is a
sampling problem (one member per group per epoch) rather than a storage one.
