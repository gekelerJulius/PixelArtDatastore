# Pixel art is not a photo

Read before resizing, hashing, measuring, augmenting or feeding pixels to a model. The short form is in
[CLAUDE.md](../../CLAUDE.md).

Every image library's defaults assume a photograph, and on pixel art each is a
silent bug (§ 14eo).

* **A measurement reads pixels that exist.** Counts, palettes, hashes, grids
  and `pixels` stats run on the native grid (`clean` restores it); any shrink
  is NEAREST (`features.fit`). BILINEAR, BICUBIC, LANCZOS and BOX invent
  colours.
* **Enlarge by an integer, with NEAREST.** Otherwise a 16 px sprite at 384 is
  a 24x bicubic gradient; a non-integer NEAREST factor makes uneven pixels.
  `caption.prepare` does this; call it.
* **The model's own final resize is the model's business.** SigLIP read
  integer NEAREST + BOX worse than its own bilinear (-0.010 top-1). A change to
  what a stored model sees needs its eval *and* a re-embed (p1 cos 0.90).
* **Alpha is not a colour.** RGB under alpha=0 is junk in 5.5% of live files,
  so anything reading colour masks by alpha. A `P` image with a transparency
  index goes through `convert("RGBA")` first. A new stage feeding a model
  composites onto one fixed background and says which; the stored embedders
  keep `convert("RGB")` (compositing measured neutral and would move their
  vectors). 31% of transparent files have semi-transparent pixels, mostly
  glows and shadows, so that does not mark an image as not pixel art (§ 14ep).
* **Tolerance is only for lossy files.** `detect_scale` forgives JPEG noise,
  `pixel_scale` does not; on a lossless file tolerance invents a grid.
* **Augment inside the medium:** flips, right-angle rotations, grid-aligned
  crops, integer scales. Colour jitter, bilinear random-resized-crop and free
  rotation make images that are not pixel art.
