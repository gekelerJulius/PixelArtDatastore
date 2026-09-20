# § 14dd. `dither` and `aa` were paying for the same decode twice (2026-09-14)


Both scores are a local relation between neighbouring pixels of one file:
`dither` counts 2x2 near-colour checkerboards, `aa` counts pixels blended
between their two opposite neighbours. As two stages each did its own
`Image.open` + `convert("RGB")` + NEAREST downscale, and the decode is the
whole cost - the arithmetic is one numpy pass over an array that is already in
memory.

`probes/pixels_decode.py`, uniform samples of live images, cores 8-19 with the
pipeline up:

| n | separate | one decode | |
|---|---|---|---|
| 400 | 29.8 ms/img | 22.0 ms/img | **1.35x** |
| 200 | 38.9 ms/img | 27.2 ms/img | **1.43x** |

The spread between the two draws is the sample, not the change: the cost is
dominated by whichever big sheets a draw happens to contain, which is also why
the per-image figures are far above the 8.6ms and 9.6ms § 14al and § 14at
measured on their own caps. Over 689,529 live rows this is ~5.7h against ~4.2h
single-process.

**It answers identically, and that was checked rather than argued**: max
|difference| **0.0** on both columns over 120 images. Nothing about the
measurement moved - the two caps stay where they were calibrated (aa 512,
dither 1200), because `features.small` downscales the one decoded array twice
and a second NEAREST resize of an in-memory array is free beside a second file
decode.

Shipped as the `pixels` stage (`pad/pixels.py`); `dither.py` and `aa.py` keep
the scoring functions, since that is where their rejected alternatives are
written down. The generalisation is the point: two stages over the same file
that each decode it are one stage, and the ratio is however much of them is
the decode.
