# Scene model


### No curriculum here

klein has already had a web-scale pretrain, at a scale we cannot approach. Feeding it
non-pixel digital art spends adapter capacity re-teaching what it knows and
risks drift. **Train the scene LoRA on pixel art only, from the first step.**

The one thing worth borrowing is the *ordering within* pixel art: start on the
cleanest, most canonical material (high `pix_conf`, low `reject_p`,
artist-titled), then widen. That is a data-quality ramp, not a style curriculum,
and it is a different thing.

### Resolution: an integer scale that lines the art up with the latent

An art pixel that covers whole VAE cells survives the round trip, and one
that straddles them gets smeared. FLUX.2's VAE downsamples 8x with 32
channels, and the round trip was measured with no training
(`docs/measured/pixels-and-sheets.md § 14jn`). From 6x up, `clean` finds the
scale on 0.94-0.99 of rows, against 0.30-0.81 at 2-4x. The drawing survives
where a palette's shades are 16+ levels apart (0.977 [0.942, 0.994] of rows
at 8x) and merges where they are under 4 apart (0.116), because every colour
drifts by 2-4 levels. So the buckets are native size times 8, or 6 where 8
does not fit 1024. That is not a fixed 512 square. A scene over ~170 px
native has no grid-safe scale inside 1024: it is generated larger, which is
unmeasured on 12 GB, or left out.

### Sprites as a second arm

The same LoRA run trains a sprite arm: single-subject rows from
`sprite-anneal`, upscaled by that integer, composited per [alpha](alpha.md).
It is the baseline the from-scratch [sprite model](sprite-model.md) has to
beat, and if it is good enough, that model is not built (TODO 156, 157).

### Snapping during sampling

`clean` after the last step is the floor. The second arm in
`pad bench gen` projects klein's clean-image estimate onto the detected grid
and palette over the last few steps, so the sampler finishes on the grid
rather than being snapped to it afterwards. It costs no training; it stays
if its on-grid rate beats `clean` alone without lowering prompt cosine.

### Reference conditioning

klein handles reference images internally. What is normally missing is the data:
*same subject, different pose* pairs. We have them.

* **Character ref** — frames of one animation. There is no `animation` group
  kind (`groups` holds copy, sheet and variant), so the frames come from the
  567,938 live animated files (TODO 56) and from sheet cells read off the kept
  sheet's grid. Reference = frame A, target = frame B, caption describes B's
  pose. A `variant` family is a colour-only pair.
* **Style ref** — `image_author` resolves a person or game on 97.4% of live rows
  (§ 14fz). Two pieces by one person are same-style, different-content; a game
  key is not, because a game has several artists. TODO 155 reads each source
  before it enters `gen_set_refpairs`.

### Sprite-conditioned scenes

"Sprite → scene containing that sprite" pairs do not exist as such. Three
sources, mixed:

1. **Self-supervised crops** (unlimited, do most of the work). Crop a region of
   any scene; crop is the reference, full scene is the target. Teaches the
   mechanism — place this element into a larger image, consistently.
2. **Asset packs** (the real signal, and almost absent: OpenGameArt is 12,245
   live rows on 2026-10-19, and the game subs' screenshots were retired as
   screenshots, § 14jk; TODO 155 counts what is left). OGA submissions and itch.io
   projects bundle sprites *and* screenshots of them in use. `meta` carries the
   pack/project title and page url, so pack membership is recoverable; group by
   submission and any (sprite, screenshot) pair from one pack is a training
   pair. This is the cross-domain case — reference is an isolated sprite on a
   flat background, target is that sprite in context — and it is the case that
   matters. Expect tens of thousands of pairs, which is plenty for a LoRA.
3. **Sheets.** A sheet and its cells are already a group. Cell-as-reference,
   sheet-as-target teaches multi-instance consistency.

Weight crops heavily early, ramp pack pairs up late — the same annealing logic
applied to pair quality instead of style.
