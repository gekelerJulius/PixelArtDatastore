## 158. klein's VAE round trip: which integer scales survive, before any LoRA

* **Status quo** - the scene model and klein's sprite arm (156) both rest on
  "a pixel-art image upscaled by an integer comes back through the VAE, and
  `clean` undoes the rest" ([why the split](../../docs/generation/why-split-falls-where.md)).
  Nobody has measured it. The scale each bucket trains at, and the ceiling of
  the whole klein route on sprites, are both that number.
* **Improvement** - encode and decode ~2,000 gated rows (sprites and scenes,
  stratified by native size and `n_colors`) through FLUX.2 klein's VAE at
  each integer scale that fits 512-1024 px, run `clean` on the output, and
  report per scale: `clean` finds the true `pixel_scale` (rate, with
  `util.ci`), the share of native pixels that come back exact, and colours
  out against `true_palette`. Confirm the VAE's downsample factor from its
  config while there. Yardstick: the smallest scale whose exact-pixel share
  has a lower bound >= 0.99 is the training scale per bucket; if none
  reaches it, the klein route has a measured ceiling and 157 is the answer
  for sprites.
* **Code ready** - partial: `clean` and `features` as they are; the VAE is a
  `diffusers` load of klein's `vae` subfolder. A probe in `probes/`.
* **Time** - ~1h, most of it the download; the pass is minutes of card
  under bf16.

**2026-10-19, measured (§ 14jn).** The VAE is 8x, 32 channels. The bar as
written fails, and it was the wrong shape: 0 of 5,153 round trips come back
*exact*, because every colour drifts by a median 2-4 levels. Scored on
structure instead (each pixel nearest its true palette entry, a row passes
at 0.99), the drawing survives from 6x up. `clean` finds the scale on
0.94-0.99 of rows there, against 0.30-0.81 at 2-4x. What fails is close
shades, not scale: at 8x, palettes 16+ levels apart pass 0.977
[0.942, 0.994], and under 4 levels apart pass 0.116 [0.074, 0.171]. So 156
trains at 8x (6x where 8x will not fit 1024). Scenes over ~170 px native
have no grid-safe scale. The fine-ramp third is where 157 can beat klein.
