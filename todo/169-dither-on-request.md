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
