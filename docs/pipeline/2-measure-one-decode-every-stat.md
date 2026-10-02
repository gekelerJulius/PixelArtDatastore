# 2. `measure` — one decode, every column of `image_stats`

`pad/pixels.py` is the stage; the scorers stay in `outliers.py`, `dither.py`,
`aa.py` and `snow.py`, which is where their rejected alternatives are written
down. Pending is `measured_at IS NULL`, stamped in the same statement as the
columns.

**It was `stats` and `pixels` (and before that `dither` and `aa`), merged each
time on a measurement.** All of them opened `COALESCE(clean_path, path)` and
wrote columns of the same row, and the decode is the cost: dither + aa
**29.8ms separate against 22.0ms from one open** (`probes/pixels_decode.py`),
then stats joining them **16.30ms paid twice against 10.47ms once**, 1.08x on
the combined stage plus one of two pending scans
(`probes/stats_pixels_decode.py`, redesign § 8). The price of one predicate is
that a new stats column re-pends the dither/aa decode too.

What it writes:

* **The outlier axes** (`outliers.measure`: brightness, contrast, saturation
  spread, colour cast, colourfulness, hue concentration, edge density,
  entropy, ...). `/outliers` turns each into a robust z-score (median/MAD - a
  corpus full of oddities would otherwise widen its own yardstick) and sums the
  deviation past `MILD`. Not a max: mildly weird on eight axes deserves review
  as much as extreme on one.
* **`noise`**: the median distance from a pixel to its own 3x3 median, 0 at
  the corpus p95 because pixel art is flat between its edges; a grain overlay
  reads 8 to 18. Nine 192x192 windows, because one centre window misses an
  overlay on part of a wide image.
* **`dither`** counts 2x2 checkerboards of two similar colours and **`aa`**
  counts pixels that are a *mixture* of their two opposite neighbours - the
  exact complement. `dither` is a purity instrument (0.761 [0.668, 0.844] at
  >= 0.056, docs/measured/attributes.md § 14at); `aa`'s useful tail is the
  negative one (`hard pixels` 0.957 at coverage 0.30, § 14al). Their caps
  differ (aa 512, dither 1200) and stay as measured: one decoded array
  downscaled twice with NEAREST.
* **`snow`**: a canvas of random pixels (`pad/snow.py`).

`notpix`, `emb_iso` and `cap_iso` are columns of the same row written by other
passes (`medium`, `pad outliers`).

An unreadable image still gets its stamp, with NULL columns, or it would starve
every cheaper stage forever. It is a stage rather than a one-off pass because
it orders `/label` sub-decks and feeds `suspects` and `reject`: a row the
scraper adds and nothing has measured is invisible to all three.
