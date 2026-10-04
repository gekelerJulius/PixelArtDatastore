## 117. A lossy or resampled copy is saved as a frame (low priority)

* **Status quo** — `variants.relation` proves `copy` only on equal pixels,
  after undoing an integer NEAREST upscale. A JPEG re-save or a non-integer
  resample of the same drawing fails it, and an untapped member of a
  `/pairs?draw=groups` card that failed it is saved as `frame` (entry 16):
  it stays live and gets its own caption. On a 2% block sample of the live,
  unjudged suspect edges (`probes/lossy_share.py`, 26,149 edges): a JPEG
  side 0.43% [0.35, 0.52], a different canvas 11.2% [10.9, 11.6], of which
  same aspect - the resample shape - 2.2% [2.0, 2.4]. A second sample read
  9.6% for the canvas, so the block sampling is wider than those intervals.
  The other ~9% are crops and pads, which are not copies.
* **Improvement** — a tolerant test beside the exact one: both sides on one
  grid (`clean`'s native grid, or the smaller canvas by NEAREST), then a copy
  is a small difference everywhere and a frame a large one somewhere. A JPEG
  moves most pixels a little; an animation frame moves a region all the way.
  Yardstick: precision ≥95% (upper bound) on its `copy` claims against a
  person's verdict, since a false copy retires a real image.
* **Code ready** — no. The labels are the blocker: of the 73 hand `copy`
  verdicts the exact test could not prove, 63 point at purged files, and 3 of
  the 10 readable ones change 8-30% of pixels by >64, so "copy" in that set
  is looser than "same pixels, lossy". The group card has no way to say
  "same image" for an unproved member - it would need a third tap state.
* **Time** — ~2h for the tap state and the test, then ~200 cards. Worth at
  most ~2.6% of suspects (~17k images) captioned twice, so it waits.
