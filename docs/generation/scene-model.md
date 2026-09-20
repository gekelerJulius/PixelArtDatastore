# Scene model


### No curriculum here

klein has already had phase 1, at a scale we cannot approach. Feeding it
non-pixel digital art spends adapter capacity re-teaching what it knows and
risks drift. **Train the scene LoRA on pixel art only, from the first step.**

The one thing worth borrowing is the *ordering within* pixel art: start on the
cleanest, most canonical material (low `notpix`, licensed sources,
artist-titled), then widen. That is a data-quality ramp, not a style curriculum,
and it is a different thing.

### Reference conditioning

klein handles reference images internally. What is normally missing is the data:
*same subject, different pose* pairs. We have them.

* **Character ref** — `groups` of kind `animation` or `variant`. Reference =
  frame A, target = frame B, caption describes B's pose. Sheet cells sharing a
  `meta.sheet_of` work the same way.
* **Style ref** — OGA carries the author in `meta`. Two pieces by one author are
  same-style, different-content. OpenGameArt is 53% of the corpus (2026-09-11).

### Sprite-conditioned scenes

"Sprite → scene containing that sprite" pairs do not exist as such. Three
sources, mixed:

1. **Self-supervised crops** (unlimited, do most of the work). Crop a region of
   any scene; crop is the reference, full scene is the target. Teaches the
   mechanism — place this element into a larger image, consistently.
2. **Asset packs** (the real signal, harder). OGA submissions and itch.io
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
