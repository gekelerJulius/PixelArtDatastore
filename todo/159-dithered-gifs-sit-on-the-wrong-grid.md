# 159. Dithered GIFs sit on the wrong grid: the rule is in `clean`, the live rows are not re-cleaned

* **Status quo** - `clean.restore` now cleans a GIF that the exact grid
  leaves at k = 1, with >= 200 colours, as lossy when `clean.dither_grid`
  finds a near-mode grid with >= 0.9 of its strong changes on the
  boundaries (docs/measured/pixels-and-sheets.md § 14ju). New ingests get
  it. The 18,515 live GIFs already cleaned at k = 1 with >= 200 colours
  (15,192 of them reddit/itch) have not been re-cleaned, so ~9% of them
  (~1,670, 0.090 [0.064, 0.122] on 400) are still stored as a noisy 4x
  upscale with `was_lossy = false`.
* **Improvement** - re-clean those rows. Yardstick: of the rows re-cleaned,
  the share at k > 1 (expect ~0.09) and an eye on 50 of them. § 14ju has
  already measured the gate and taste on 38: P -0.001 [-0.010, +0.008],
  pref +0.007 [-0.025, +0.039]. The gain is the native grid and the
  `was_lossy` flag the generator's tables filter on, not a gate decision.
  The retired half was measured and ruled out (0.003 / 0.023 rescued,
  § 14ju). A second part, a per-cell grid phase in `clean.montage`, would
  recover the 11 of frame 0's 49 that a frame size off a multiple of k loses.
  It is not booked, since the exact path has the same limit.
* **Code ready** - yes:
  `taskset -c 8-19 .venv/bin/python -m pad clean --redo --where "state = 'live' AND path LIKE '%.gif' AND pixel_scale =
  1 AND n_colors >= 200"`
  (blocked in-session by the permission classifier as a shared-store write,
  2026-10-20). It clears `clean_path`, so the GPU stages wait on the pass,
  and a rewritten row drops its vector and re-embeds.
* **Time** - minutes of CPU for 18,515 rows; ~1,670 re-embeds are seconds
  of card.

**Why it matters to the generator**: `probes/iris_head.py` and 153's tables
draw `was_lossy = false` rows at their stored native size, so a dithered GIF
enters training as a 4x-upscaled image with noise in it, which is exactly
the off-palette in-between colour the CE loss is meant to stop teaching.

**2026-10-22** - not a plain `pad clean --redo` over the 18,515: `run` counts
any row with a montage (`"grid" in info`) as rewritten, so it would drop the
vector, stats and gate scores of every animated one whether its pixels moved
or not. Scan first and redo only the ids whose grid changes, as
`probes/jpeg_phase.py` did for JPEGs (§ 14jz).
