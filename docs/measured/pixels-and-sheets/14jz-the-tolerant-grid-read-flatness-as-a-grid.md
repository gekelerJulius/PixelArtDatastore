# § 14jz. The tolerant grid read flatness as a grid: most JPEGs stored at k > 1 were photos, paintings or the wrong k; a lattice test on luma at every phase replaces it (2026-10-22)

The image-path review (bookkeeping.md § 14ka) asked why `clean._detect`, the
tolerant grid for lossy files, only searched blocks starting at (0, 0). A
phase fallback found 15 of 400 live JPEGs left at k = 1 (0.038 [0.021,
0.061]) on a grid offset from the corner, every one an upscaled sprite or
game screen by eye. Measuring that fallback turned up the larger fault, in
the (0, 0) search itself.

**The fault.** `_block_dev` calls a block flat when its *mean* deviation from
its median is within `FLAT_TOL` 8, and `_detect` took the largest divisor of
gcd(w, h) whose content blocks were 90% flat. A smooth photo passes that at
almost any k, because a 32 px block of a blurred surface has a small mean
deviation, so a blurred noise field at 512 px was restored at **k = 64**, to
8 px (`tests/test_clean.py::test_smooth_photo_has_no_grid`). The colour guard
after it, that a real factor only removes colours, never fires: a median
always removes colours.

**What it did on the store.** 86,164 of 143,577 cleaned live JPEGs (0.60)
were stored at k > 1.
* 30 rows by eye (the lowest ids of a `TABLESAMPLE REPEATABLE (7)`, mostly
  r/PixelArt, so the cleanest population): 17 real grids; **9 wrong**, 0.30
  [0.147, 0.494]: a painted portrait at k 20, a storm painting at k 8, a
  rotated photo of a print, a dark photo at k 40, a photo of a screen, two
  wrong phases, and a silhouette at twice its k; and 4 drawn at a non-integer
  scale, which no integer k restores.
* A cat photo at 1152 px became 36 px at k 32, and a sunset at 4032 px became
  64 px. Every stage reads the derived file, and the medium gate scored the
  thumbnails as pixel art: pix_conf 0.86-0.99 on six of them, and 97% of
  live k > 1 JPEGs sit over 0.5.
* The newer arrivals are worse. 400 of the newest k > 1 rows (r/Terraria,
  r/StardewValley, reddit-authors) had 358 (0.895 [0.861, 0.923]) under 0.9
  of their strong changes on the (0, 0) lattice, and some sat at k 40-64 with
  a share of 0 (`probes/jpeg_origin_edge.py`).

**The test that separates them.** The share of strong changes (> 48) that
land on the block lattice, per axis, at the phase holding most of them: the
edge test `dither_grid` already used for GIFs, at `DITHER_EDGE` 0.9 (the
smaller axis). In an upscale every strong change is on a boundary, and a
photo's sit at chance, 1/k. On RGB it fails JPEG's own encoding: 4:2:0
chroma smears a colour edge across the boundary, and an 8x NEAREST upscale
saved at q95 read k = 1. On luma, which JPEG keeps at full resolution:

| luma threshold | 80 synthetic upscales (40 pixelgpt sprites x8, q95 + q80, 4:2:0) | the 17 real grids | the 9 wrong | the 4 non-integer |
|---|---|---|---|---|
| 16 | min 1.00 | min 0.74 | max 0.52 | 0.26-0.33 |
| 24 | min 1.00 | min 0.83 | max 0.54 | 0.28-0.36 |
| 32 | min 1.00 | min 0.91 | max 0.57 | 0.28-0.37 |
| **48** (`DITHER_STRONG`) | **min 1.00** | **min 0.96** | **max 0.59** | 0.27-0.38 |

**Shipped.** `_detect` now asks the lattice test of every k from 64 down,
at the phase it finds, before any median is paid, and only then the
flatness test on the aligned blocks. The (0, 0)-only divisor search is gone
(a partial border block is edge-padded by `_align`, as the shifted path
already was). The non-integer upscales keep their size and their noise,
which loses a denoise and keeps the image, where a false grid loses it.

* pixelgpt ground truth (`tests/test_clean.py::test_against_known_palettes`):
  q95 40/40, q80 35/40, the same as the old detector on both.
* Cost: **0.116 s against 0.197 s** a k = 1 JPEG and **0.208 s against
  0.648 s** a k > 1 one (150 of each, one core). A photo now fails on a
  bincount instead of a median per divisor.

**By eye, on the new detector** (original against what is stored or what
restore now writes):
* 40 random live k > 1 rows (`setseed(0.22)`, `ORDER BY random()`): 29
  change (0.725 [0.561, 0.854]). 14 are fixes: 12 damaged stored restores
  (photos, paintings and anime art blocked at k 5-40, one k 10 that is a
  k 3), and 2 moved to their right k (2 -> 4, 2 -> 16). 11 are neutral: a
  k = 2 on smooth digital art that barely touched it, or a flat crop. The 4
  that looked like real pixel art were all non-integer, every k at chance
  (0.36 at k 3, 0.51 at k 2): **0 integer grids lost of 29, [0, 0.119]**.
* 16 k = 1 rows the new search gives a grid, and 12 k > 1 rows it moves to
  another k (first 5,000 ids scanned): all 28 faithful by eye.

**The corpus.** `probes/jpeg_phase.py` runs `_detect` and the colour guard
over every cleaned live JPEG and writes the ids whose k changes;
`pad clean --redo --ids` re-cleans only those, because `run` counts every
lossy row as rewritten and a blanket `--redo` would drop the vectors and
gate scores of 143k rows whose pixels did not move.

RESULT-PENDING (todo/173): the scan stopped at 120,000 of 143,577 with 3
unreadable, and 54,930 change k (46,645 k > 1 -> 1, 4,593 1 -> k > 1, 3,472
to another k). The redo has not run.

Not covered: a row whose k is unchanged but whose phase moved, and lossy
WebP, which the scan does not read (`clean._lossy` decides that from the
codec, not from anything in SQL).
