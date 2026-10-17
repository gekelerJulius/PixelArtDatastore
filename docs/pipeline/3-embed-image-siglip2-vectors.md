# 3. `embed-image` — SigLIP2 vectors


The corpus's primary image vector, 1152-d, one per image. Sprites are
upscaled nearest-neighbour before the processor sees them: handing a 16×16
sprite straight to a 384px encoder means a 24× bicubic upsample, which turns
every hard edge — i.e. the entire drawing at that size — into a gradient.

First GPU stage because everything on the `vec` lane (`split`, `arrival`,
`medium`, `reject`), `align`, `noun-tags`, `scene` and every probe read its vector (`neighbours` did until 2026-10-16).
Pending is `embedded_at IS NULL`. Changing the `siglip2` repo would silently invalidate
every stored vector, so challengers are benchmarked under a new name instead.
