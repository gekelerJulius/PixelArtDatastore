# Where the goal stands

part of [Past DDO: what the critics read, what the literature adds, and the next steps per outcome](../past-ddo.md) ·
next: [What the pixel critic was reading: saturation](02-what-the-pixel-critic-was-reading-saturation.md)

| requirement | state | evidence |
|---|---|---|
| grid | met | late projection: every sample is on its native grid by construction |
| palette | count off with a fixed k, met with `NCOL=prompt` | DDO r1 at k = 16: log colours -0.87 against its real (below) |
| dithering | present, weakly prompt-led | soft rho 0.57 under `NCOL=prompt`; dither rho 0.24 [-0.01, +0.44] |
| SigLIP critic | **fails at n = 256** (the n = 64 tie was power and selection) | bench256 0.850 [0.815, 0.882] against floor 0.475 [0.427, 0.528] |
| pixel critic | **fails at n = 256** | bench256 0.614 [0.568, 0.661] against floor 0.430 [0.381, 0.479] |
| prompts | subject followed | R@1 0.953 against the reals' 0.938 |
| crisp | met | no soft edge survives projection |

The chroma factor was picked on these 64 prompts out of three tries (x1.0, x0.8, x0.67, then
x0.9). That is selection on the bench, so it is not a pass until bench256's 192 unseen prompts
repeat it at n = 256 against that bench's floor (pixel 0.430, SigLIP 0.475, +-0.05).
