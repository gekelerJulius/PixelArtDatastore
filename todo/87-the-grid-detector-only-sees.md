## 87. The grid detector only sees grids that start at (0,0) and divide gcd(w,h)

* **Status quo** - `features.pixel_scale` (lossless) and `clean.detect_scale`
  (lossy) try only factors of `gcd(w, h)`, with blocks anchored at the
  top-left pixel. An upscale that was cropped by a non-multiple of k, padded,
  or has a border strip falls to `pixel_scale = 1` and is stored, captioned
  and embedded at k times its native size. How many rows that is has never
  been counted. `clean` also keeps no reconstruction error: nothing records
  how far an image is from *any* grid, which an outside design review proposed as a
  deterministic "not really pixel art" signal next to `medium`.
* **Improvement** - a kill-gate first, a fix only if it passes. Draw 400 live
  rows with `pixel_scale = 1` and `native_w >= 128`, and run a probe that
  tries every k in 2..16 at every offset (dy, dx) in [0, k)², on the image
  cropped to whole blocks, with the same exact/tolerant test the two
  detectors use. **Kill if** fewer than 1% of the sample (upper bound < 2%)
  has a grid the detectors missed - at 5.03M live that bounds the damage to
  a size not worth a re-clean. Pass, and the fix is an offset search inside
  the two functions (their comments say why they are two), a `clean
  --redo` over the rows it would change, and the probe's residual as a
  stored column if it separates `medium`'s rejects from its keeps.
* **Code ready** - no. The probe is ~40 lines over `features._blocks`-style
  reshapes; `clean.restore` is the place a fix lands.
* **Time** - ~2h for the probe and the sample, CPU only. The fix, if it is
  earned, is a CPU re-clean plus a re-embed of the rows that changed.
