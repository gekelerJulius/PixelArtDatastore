## 82. The axis catalogue: one recipe, several named directions

* **Status quo** - two axes of `emb_image` are named and measured, by two
  different methods. Colour came free from an exact equivalence: `groups
  .kind='variant'` is a proved palette bijection, so the within-family residual
  *is* the colour difference and no labels were needed (§ 14ed, wide and
  shallow - 64 axes, 0.526 of a unit vector's energy). Medium needed labels and
  a fitted head, and folded to rank 6 holding 0.0161 (§ 14ec, narrow and
  sharp). Everything else in the 1152 dimensions is unnamed.
* **Improvement** - the same two recipes applied to the axes we already have a
  handle on, so that "content" in entries 79-81 is a remainder of a *catalogue*
  rather than of two things:
  * **fitted heads over columns already stored, minutes of CPU each** - an
    axis whose *detector* we trust needs no synthesis and no annotation, only
    its column. `image_stats.dither` is the case: `pad/dither.py` scores a 2x2
    checkerboard fraction on the native grid, entry 32 certified it (§ 14al,
    § 14at), and it is filled on **4,682,133 rows with 57,440 above 0.05** - a
    free, corpus-wide, two-class label set, which is a *better* fit population
    than the 1,614 `human_medium` labels § 14ec had to work with. `aa` is the
    same shape, and so is `notpix`. The only thing a detector must clear first
    is the § 14u trap: check the head is not simply re-learning the detector's
    own threshold, by scoring it on the band where the detector abstains.
  * **exact-pair residuals, no labels, minutes of CPU each** - for the axes no
    column measures: the residual between an image's vector and that of a
    transformed copy that provably changes one thing - a horizontal flip
    (chirality), the same sprite flattened onto an opaque background
    (background/transparency), the same sprite rendered at 2x/3x/4x (pixel
    scale, and `features.pixel_scale` says which images have an exact grid to
    rescale). Nothing here is written, ingested or shown to a person - the
    transformed copy exists in memory for one forward pass and is discarded.
  * **fitted heads, labels we already own** - perspective and style are written
    per variant family by `attrs` and read through `image_facets`, so the
    labels exist without asking anyone; fold, centre, SVD, exactly as
    `probes/medium_axes.py` does for medium.
  * **and check the catalogue against itself** - principal angles between the
    subspaces. If perspective's directions sit inside colour's 64, the
    decomposition is not one, and entry 81's remainder is not what it says.
* **Yardstick** - per axis, the two-sided test § 14ec and § 14ed both use: the
  axis's own head must fall to chance when its subspace is removed, recolour
  retrieval and the KnownWorld classes must survive, and a random orthonormal
  control at matched rank must be flat. An axis that fails either half is not
  an axis, it is a rank.
* **Code ready** - **partial**. `probes/colour_axes.py` is the template and
  only its `families()` changes for each exact-pair axis; the facet heads reuse
  `probes/medium_axes.py` whole.
* **Time** - roughly an hour of CPU per axis, and they are independent, so this
  is a background queue rather than a project.

**2026-09-27 — raised from low priority.** The catalogue is the generator's
conditioning interface: content (entry 101; not a linear span, § 14fd), style (entry 103), palette
(§ 14ed), medium (§ 14ec), perspective and the SEEN four. Style joins the list
with the triplet deck as its eval, since no column measures it and author is a
confounded proxy. The label-starved axes get their answers from entry 99's
scheduler rather than waiting on a focus url.

**2026-09-28 — done (§ 14ff).** Dither (rank 23), aa (25) and perspective (70,
a rank rather than an axis) pass the two-sided test. bg (32) passes, but it
sits 0.63 inside colour and costs the kind head -0.118. The horizontal flip
fails: removing it costs recolour -0.026. 2x/3x NEAREST is near-invariant, so
no scale axis is fitted. Style was left to entry 103. The bases are in
`STORE/axes/v1.npz`, with their ranks in `v1.json`.
