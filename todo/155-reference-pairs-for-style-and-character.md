## 155. Reference pairs for style and character copy: count them, then read them

* **Status quo** - copying style and copying character from a reference are
  two of the [requirements](../docs/generation/requirements.md)' four musts,
  and `refpairs` is the only set no query exists for. The
  [scene model](../docs/generation/scene-model.md)'s sources were written
  against a corpus that has moved: there is no `animation` group kind
  (`groups` holds copy 393,667, sheet 195,421 and variant 159,826,
  2026-10-19); OpenGameArt is 12,245 live rows, not the 53% it once was, so
  "tens of thousands" of asset-pack (sprite, screenshot) pairs has no source;
  and the game subs' screenshots, the nearest thing to sprite-in-context,
  were retired (§ 14jk). What is there: 567,938 live animated files whose
  frames are same-character pairs for free (entry 56: 150 frames/s, 2.9 h for
  all of them), variant families (a recolour is a colour-only pair), sheets
  (cell -> sheet), `image_author` for same-hand pairs (entry 109's merges,
  103's style vector) and crops of any scene.
* **Improvement** - a count per provenance (frames, variants, sheet cells,
  same author, crops) over the gated, live pool, and then 100 cards per
  provenance asking "same character?" or "same style?". Yardstick: a
  provenance enters `gen_set_refpairs` when its lower bound is >= 0.80;
  same-author pairs are expected to fail it on style for a game key
  (several artists), which is why the key's `kind` is carried. The mix
  weights stay a column, per data-selection.md.
* **Code ready** - partial. Frames: `groups.frames` and the montage grid;
  the extraction is entry 56's. Variants, sheets and authors are queries.
  The cards are a `/label` deck of a new shape (two images, one question).
* **Time** - ~a day of work plus ~500 cards (~15 min), CPU only. Entry 56
  becomes the character half of this one rather than a low-priority extra.
