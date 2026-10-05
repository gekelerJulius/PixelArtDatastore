## 125. Labels the corpus already proves: GIF frames, sheet cells, proved families

* **Status quo** — several decks ask a person what the store can already
  prove. 39 wants ~96 more `/pairs` "frame" verdicts to test whether a VLM
  tells a frame from a different sprite, while every animated GIF holds
  frames of one drawing by construction (53% of them have a frame below
  0.95 cos from frame 0, § 14dv, so they are not trivially easy), and
  `clean.montage` already tiles them. 118/119 label object instances by
  hand while a montage's or a sheet's cells (`objects.cells`) are one
  object each on a common backdrop. `variants` proves `copy` and
  `recolour` exactly. Of the 414 `pair_verdicts`, 22 are frames.
* **Improvement** — draw the *positive* half of each such deck from the
  proof and spend cards only on the half nothing proves: 39's positives are
  frame pairs from one GIF (frame k vs 0), its negatives two different
  sprites a person confirms; 118's composites already do this for objects,
  and sheet cells are the real-image version of the same thing (pieces
  within one cell = one object). Yardstick, per deck: the instrument's
  score on free positives is within ±0.05 of its score on the 22 hand
  frames (a TOST at that bound) - if not, the free half is a different
  population and is dropped.
* **Code ready** — partial: frames by `clean.montage` (grid in
  `image_side.meta`) or Pillow's `ImageSequence`, cells by `objects.cells`.
  No deck draws positives from either.
* **Time** — ~2h for 39's free half; halves its cards. The cells-as-objects
  read for 118 is a second ~2h once 118 asks for real labels again.
