## 169. Dither on request: the ordered projection when the prompt asks for it

* **Status quo** - dither follows the prompt weakly: rho +0.24 [-0.01, +0.44]
  between a fake's dither share and its real's (DDO r1 x0.8); "dithered
  shading" prompts drew about a third of their reals' 0.090 under EMA30. DDO
  round 1 draws checker dither in skies unprompted, which is the
  hand-placed pattern pixel artists use (docs/generation/past-ddo.md).
* **Improvement** - the projection's existing `dith` arm (ordered dither
  between the two nearest palette colours) only on prompts carrying the
  dither tag, `pal` elsewhere. Yardstick: dither share on tagged prompts
  towards the reals' 0.090, untagged prompts unchanged (reals 0.014), pixel
  C2ST no higher than `pal`'s on the same 64.
* **Code ready** - partial: the `dith` arm exists; choosing it per prompt is
  a few lines in `iris_palsample.py`.
* **Time** - ~25 min of card, after 168 fixes the sampler.

### 2026-10-22: the projection, offline, on round 1's bench

The `dith` and `pal` arms of `matched_x0_ddo` (DDO r1, CFG 3) drew the same noise, so
"dith where the caption says dithered, pal elsewhere" is a composite of two existing sample
sets, scored at chroma x0.8 (`scratchpad/score_mix.sh`, 13 of 64 prompts tagged):

| arm | dither tagged | untagged | dither rho | pixel C2ST | SigLIP C2ST | named-stats |
|---|---|---|---|---|---|---|
| reals | 0.090 | 0.004 | - | - | - | - |
| `pal` | 0.047 | 0.019 | +0.24 [-0.01, +0.44] | 0.467 | 0.500 | 0.779 |
| composite | 0.043 | 0.019 | +0.34 [+0.11, +0.52] | 0.447 | 0.505 | 0.788 |

The rank follows the tag better, but the tagged images drew *less* dither on average,
and across all 64 the `dith` arm pushes the soft share from 0.245 to 0.380, which is
the gap the named critic already reads (0.25 against 0.10). An ordered dither between
the two nearest palette colours is a low-contrast ramp. The convention is a checker
between distinct colours, and that comes from the drawing and not from the quantiser.
The critics see no harm, and the change is not the fix either. The untagged prompts
over-dither as much as the tagged ones lack it (0.019 against 0.004): round 1's sky
checker is unprompted.

**Next:** guide the style paragraph on its own (`STYLE_CFG`, composable diffusion /
InstructPix2Pix two-scale guidance). That is one more forward per guided step, 1.5x the
cost. The arm is queued as chain-v's third step at STYLE_CFG 6 against CFG 3. Yardstick:
the tagged/untagged gap in dither share widens towards the reals', with the critics no
worse than `pal` on the same 64.
