# § 14jo. The owner's 5s dither 8x as often as the 2s and 3s, between colours whose midpoint the palette lacks; klein's VAE does not single the dither out from 6x (2026-10-20)

Behind [dithering](../../generation/dithering.md). The owner's claim was that
dithering is common in the 4s and 5s, and that it is the answer to the same
uncertainty that makes a regression loss average two colours. Three CPU
probes test it. None of them needs the card.

**1. Prevalence** (`probes/dither_prevalence.py`). This covers gated live
rows with a human `pref` (NOT_BULK), with `dither` at § 14at's two cuts and
`aa` beside them:

| score | n | dither >= 0.0178 (precision 0.654) | dither >= 0.0562 (0.761) | aa >= 0.05 |
|---|---|---|---|---|
| 2 | 1,322 | 0.031 [0.022, 0.042] | 0.005 [0.002, 0.011] | 0.144 [0.126, 0.165] |
| 3 | 1,513 | 0.027 [0.020, 0.037] | 0.010 [0.006, 0.016] | 0.279 [0.256, 0.302] |
| 4 | 1,807 | 0.108 [0.094, 0.123] | 0.041 [0.032, 0.051] | 0.068 [0.056, 0.080] |
| 5 | 1,350 | **0.258 [0.235, 0.282]** | **0.106 [0.090, 0.124]** | 0.064 [0.051, 0.078] |

On `pref_pred` over a 2% sample of the gated corpus, the 0.0178 share climbs
monotonically by band: 0.014 [0.011, 0.018] under 2.5, 0.065 [0.059, 0.071]
at 3.5-4, and 0.179 [0.151, 0.210] at 4.5 and up (n=693). So the gradient
is not only in the owner's hand-picked cards. Anti-aliasing runs the other
way. A 3 is 4x as likely as a 5 to carry it. The 2x2 detector sees
checkerboards only, so every share here is a lower bound on dithering of
any kind (§ 14gn's low-colour rule is wider).

**2. Midpoints** (`probes/dither_midpoint.py`). The probe reads each
near-colour checkerboard pair in the dithered 4s and 5s (`dither` >= 0.0178,
native grid). It asks whether the pair's midpoint, which is what MSE predicts
when the model is unsure between the two colours, has a palette colour
within 9 levels L1. The chance rate is the same question over every palette
pair in the image that is as close as a dithered pair may be.

| score | n | midpoint in palette | chance | diff | pair L1 p50 | cover p50 / p90 |
|---|---|---|---|---|---|---|
| 4 | 186 | 0.177 | 0.202 | -0.025 [-0.057, +0.003] | 66 | 0.093 / 0.185 |
| 5 | 340 | 0.218 | 0.237 | **-0.019 [-0.037, -0.002]** | 62 | 0.098 / 0.210 |

**About 80% of dithered pairs have no palette colour at their midpoint.** The
dither *is* the in-between colour, built from two colours the artist has.
On the 5s, a pair's midpoint is slightly *less* often in the palette than
chance. The effect is small: the bound excludes zero, but its far end is
-0.002, so this measurement is not evidence that artists choose pairs whose
midpoint is missing. The robust reading is the level: a regression loss that
averages these pairs writes a colour off the palette four times in five. Dithering
covers a median 10% of a dithered image's pixels (p90 21%), and the pairs are
a median 62-66 levels L1 apart, around 21 a channel. That is two ramp steps,
not neighbouring shades.

**3. Through klein's VAE** (`probes/dither_vae.py`). The probe re-reads
§ 14jn's 5,153 round trips. It block-medians each decode at the true scale,
snaps it to the true palette, and counts 2x2 windows that come back exact.
It compares checkerboard windows with every other non-flat window, on rows
holding at least 20 checkerboards:

| scale | n | dither | other | diff |
|---|---|---|---|---|
| 1x | 114 | 0.083 | 0.148 | -0.065 [-0.090, -0.042] |
| 2x | 208 | 0.414 | 0.437 | -0.023 [-0.053, +0.006] |
| 4x | 221 | 0.638 | 0.644 | -0.005 [-0.035, +0.022] |
| 6x | 133 | 0.762 | 0.734 | +0.028 [+0.000, +0.057] |
| 8x | 111 | 0.773 | 0.739 | +0.034 [+0.007, +0.063] |
| 16x | 41 | 0.927 | 0.885 | +0.042 [+0.006, +0.093] |

At 1x, where the 8x VAE's latent cell spans 8x8 art pixels, a checkerboard
is the first thing to go. From 4x it fares no worse than an edge or a ramp
boundary: equivalence within -0.035 to +0.022, about a sixth of the 0.13 the
whole drawing gains from 4x to 8x. From 6x it fares slightly better, plausibly
because its two colours are 62+ levels apart while § 14jn's failures are
shades under 8 apart. **So the klein route at 6-8x does not destroy dithering
in particular.** It loses about a quarter of *every* multi-colour window,
dithered or not. The loss that would shape a dither still has to come from
training: a model that reproduces dither through its VAE is not thereby a
model that chooses to dither.

**Consequences.** Dithering is a property of what the owner wants. A
generator that cannot produce it is capped below the 5s. It is the
discrete answer to an in-between colour that is missing about 80% of the time,
so it is exactly where an averaging loss fails. The rate at which a
generated image dithers belongs in `pad bench gen` (TODO 92), read with the
same detector.
