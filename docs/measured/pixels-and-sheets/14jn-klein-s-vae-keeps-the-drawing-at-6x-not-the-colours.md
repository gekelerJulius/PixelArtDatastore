# § 14jn. klein's VAE keeps the drawing from 6x up, but only on palettes whose shades are 16+ levels apart (2026-10-19)

TODO 158. The klein route trains on `clean_path` upscaled NEAREST by an
integer and snaps its output back through `clean`. That covers the scene
model and the sprite arm the from-scratch sprite model has to beat
(docs/generation/scene-model.md). Nobody had measured whether the loop is
lossless, or at which scale.

**Setup.** `probes/klein_vae_roundtrip.py` draws 1,000 lossless gated live
rows, 250 per long-side stratum (8-32, 33-64, 65-128, 129-256 native px).
Each is composited onto the saturated colour farthest from its palette,
upscaled by every integer in {1, 2, 3, 4, 6, 8, 12, 16} that lands between
128 and 1024 px, and round-tripped through FLUX.2 klein-base-4B's VAE in
bf16, with `mode()` and no noise. That is 5,153 round trips in 12.3 min,
card at 99% and 107 W. The VAE is **8x** downsampling with 32 latent
channels (`block_out_channels` 128-256-512-512), so at 8x one art pixel is
one latent cell.

Each output is snapped two ways. *Found* is `clean`'s own lossy path: the
tolerant `_detect`, then the palette merge at `WEBP_MERGE`. *Oracle* is told
the true scale. A third reading maps the raw block median straight onto the
true palette, which is the VAE alone with no merge.

**The yardstick as written fails, and it was the wrong shape.** The bar was
a 0.99 lower bound on rows with 99% of native pixels *exact*. 0 of 5,153
rows reach it, oracle included. That is because the VAE moves every colour
by a median 2-4 levels per channel (p90 5-7), a uniform drift no viewer
sees and which `clean` re-palettes anyway. The question the route needs
answered is whether the *drawing* survives: which pixel holds which palette
entry. *Structure* is the share of native pixels whose recovered colour is
nearest their true one, and a row passes at 0.99.

| stratum | k | n | found | oracle | VAE alone |
|---|---|---|---|---|---|
| 8-32 | 4 | 199 | 0.523 [0.451, 0.594] | 0.658 | 0.658 |
| 8-32 | 6 | 240 | 0.679 [0.616, 0.738] | 0.713 | 0.792 |
| 8-32 | 8 | 250 | **0.712 [0.652, 0.767]** | 0.724 | 0.800 |
| 8-32 | 16 | 250 | 0.688 [0.627, 0.745] | 0.700 | 0.832 |
| 33-64 | 2 | 136 | 0.110 [0.063, 0.175] | 0.235 | 0.243 |
| 33-64 | 4 | 250 | 0.464 [0.401, 0.528] | 0.620 | 0.636 |
| 33-64 | 6 | 250 | 0.640 [0.577, 0.700] | 0.676 | 0.732 |
| 33-64 | 8 | 250 | **0.656 [0.594, 0.715]** | 0.684 | 0.740 |
| 65-128 | 2 | 250 | 0.160 [0.117, 0.211] | 0.312 | 0.312 |
| 65-128 | 4 | 250 | 0.472 [0.409, 0.536] | 0.540 | 0.568 |
| 65-128 | 8 | 250 | **0.552 [0.488, 0.615]** | 0.564 | 0.640 |
| 129-256 | 1 | 250 | 0.064 [0.037, 0.102] | 0.068 | 0.068 |
| 129-256 | 2 | 250 | 0.152 [0.110, 0.203] | 0.336 | 0.332 |
| 129-256 | 4 | 250 | 0.356 [0.297, 0.419] | 0.496 | 0.524 |
| 129-256 | 6 | 52 | 0.500 [0.358, 0.642] | 0.519 | 0.596 |

(The full grid, with 3x and 12x, is the probe's output.) `clean` finds the
true scale on 0.94-0.99 of rows from 6x up, against 0.30-0.81 at 2-4x.

**The failures are close shades, not drawings.** At 8x, across all strata,
split by the Chebyshev distance between a palette's closest two entries:

| closest pair | n | structure >= 0.99 | mean structure | median colours |
|---|---|---|---|---|
| 0-4 levels | 189 | 0.116 [0.074, 0.171] | 0.622 | 54 |
| 4-8 | 70 | 0.343 [0.233, 0.466] | 0.939 | 17 |
| 8-16 | 133 | 0.639 [0.551, 0.721] | 0.950 | 15 |
| 16-32 | 172 | **0.977 [0.942, 0.994]** | 0.977 | 11 |
| 32-256 | 186 | **0.973 [0.938, 0.991]** | 0.973 | 7 |

6x is within a point of 8x in every band. A palette whose shades are 16 or
more levels apart comes back drawn as it was, through `clean`'s own path.
One with shades under 8 levels apart comes back merged, because 2-4 levels
of drift spans the gap. That is 35% of these rows (259 of 750), and they are
the many-colour ramps (median 54 colours). The merge distance is not the
cause: re-snapping at merge 6, 12 and 18 moves no band by more than its
interval (scratchpad diagnostics, not kept).

**Consequences.**

* **The training scale is at least 6x, 8x by default.** At 1024 px that is
  native <= 128 at 8x or <= 170 at 6x. At 512 it is <= 64 at 8x. Scenes over
  ~170 px native have no grid-safe scale inside 1024, and 4x keeps the
  drawing on half the rows or fewer. The scene model either generates above
  1024 for them, which is unmeasured on 12 GB, or does not take them.
* **The klein route has a measured ceiling, and it is the sprite model's
  opening.** Palettes 16+ levels apart (358 of 750 rows, 48%) round-trip as
  drawn at 8x, 8-16 apart do on 0.64, and the fine-ramp third under 8 apart
  mostly does not, at any scale. A pixel-space
  model represents an exact colour by construction, so that third is where
  TODO 157 can win against klein's sprite arm. The bench reports both by
  palette gap.
* **"Exact" is not a metric for a VAE route.** `pad bench gen` scores
  structure, and colour accuracy only against a tolerance (TODO 92).
