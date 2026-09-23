# 2c. `pixels` — the two SEEN attributes arithmetic can answer


`dither.of` counts 2x2 checkerboards of two similar colours; `aa.of` counts
pixels whose colour is a *mixture* of their two opposite neighbours - the exact
complement, since dithering fakes an intermediate tone out of two pure pixels
and anti-aliasing writes it directly. `stats.dither` is a purity instrument
(0.761 [0.668, 0.844] over 8,122 rows at >= 0.056, docs/measured/attributes.md
§ 14at) and `stats.aa`'s useful tail is the negative one (`hard pixels` at 0.957
over coverage 0.30, § 14al).

**One stage and not two, since 2026-09-14.** Both are a local relation between
neighbouring pixels of the same file, so the only thing two stages bought was a
second `Image.open` + `convert` + downscale - and the decode is the whole cost.
Merged: **29.8ms an image against 22.0ms, 1.35x** on 400 uniform live images,
with both columns identical to the last bit on 120 of them
(`probes/pixels_decode.py`). The two caps differ (aa reads 512, dither 1200) and
that stays exactly as measured: `features.small` downscales the one decoded
array twice, which is free beside a second decode. `pad/pixels.py` is the stage;
the scoring functions stay in `dither.py` and `aa.py`, which is where their
rejected alternatives are written down.

It is a stage rather than a one-off pass for the same reason `sign` is: it
orders two `/label` sub-decks, so a row the scraper adds and nothing has scored
is *invisible* to those decks rather than merely late.
