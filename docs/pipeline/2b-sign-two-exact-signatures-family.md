# 2b. `sign` — the two exact signatures, and the family they imply


1.0ms an image of pure decode, and the cheapest thing in the pipeline that can
save an 0.96s one. `variants.fill` writes two hashes: `pix_sha` over the exact
pixels, and `shape_sha` over the *shape* - the image with its palette replaced
by rank order, so a recolour of a drawing hashes to the same value as the
drawing. Neither is a perceptual hash and neither has a threshold; both are
equalities, which is the whole point (docs/measured/duplicates.md § 13: the duplicate
cosine cannot tell a copy from a recolour from an animation frame, because all
of them sit at p50 0.98980).

`variants.attach` then does the incremental half of `variants.group()`: the row
joins the family that already exists for its signature, or forms one with a
loose partner that was waiting, at ~1ms and no corpus-wide rewrite. That is why
this is a stage and not a pass someone remembers to run - the scraper keeps
arriving, and an unsigned recolour is waved straight through to an 0.96s call by
`variants.not_inherited()`, which reads "no family" off the absence of a `membership` row.

A flat colour has no shape, so it gets no `shape_sha` at all: rank order over
one colour is the same for every such image, and it grouped 79 unrelated tiles
into one family before the guard existed.
