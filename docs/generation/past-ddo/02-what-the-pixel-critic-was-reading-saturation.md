# What the pixel critic was reading: saturation

previous: [Where the goal stands](01-where-the-goal-stands.md) · part of [Past DDO: what the critics read, what the
literature adds, and the next steps per outcome](../past-ddo.md) · next: [What the literature
changes](03-what-the-literature-changes.md)

`probes/critic_why.py` follows Lopez-Paz & Oquab's advice to read a C2ST's surest calls
([ICLR 2017](https://arxiv.org/abs/1610.06545)). It does three things. It fits a logistic C2ST on
ten named per-image statistics, so the gap can be pinned to a number. It reads each statistic's
AUC and its rank correlation with the CNN's score. And it draws sheets of the surest fakes and
reals.

The ten statistics are:

* dither share, log colour count, soft share and edge share (`iris_caption.style`);
* isolated pixels and mean horizontal run;
* Oklab L range and mean chroma;
* palette spacing: the median distance from each colour to its nearest other;
* the share of luminance FFT energy above half Nyquist.

**The named statistics are a stronger critic than the CNN.** They separate at 0.871
[0.803, 0.927] on EMA30 `NCOL=prompt`, where the CNN reads 0.602. On DDO r1 at k = 16 they reach
0.821 [0.745, 0.888], where the CNN reads 0.674. Of the ten, mean chroma is the one the CNN leans
on most: Spearman with its per-image score is +0.37 and +0.52.

The surest fakes on both runs are fully saturated magenta-and-violet sunsets. The surest reals
have muted, hue-shifted palettes.

Paired against its own real, each fake is more saturated in 81% of prompts (EMA30, +0.027
[+0.017, +0.037] Oklab chroma) and in 88% (DDO r1, +0.040 [+0.029, +0.051]). That is 1.37x and
1.49x the real's median of 0.074. The snap arm, which skips projection, is just as saturated
(0.110), so the excess comes from the model and not from the palette fit. Oversaturation at high
guidance is the textbook CFG artifact: [Sadat et al. 2024 (APG)](https://arxiv.org/abs/2410.02416)
and [Lin et al. 2024](https://arxiv.org/abs/2305.08891) both name it. DDO raised it further, which
is the "more contrast and saturation" seen by eye in round 1.

**The kill-gate ran on the samples already in hand** (`probes/chroma_scale.py`). It scales each fake's Oklab chroma,
keeps L
and hue, and re-runs both critics from scratch:

| DDO r1 pal | pixel C2ST | SigLIP C2ST | named stats |
|---|---|---|---|
| chroma x1.0 | 0.674 [0.579, 0.765] | 0.533 [0.428, 0.637] | 0.821 |
| chroma x0.9 | 0.521 [0.418, 0.620] | 0.504 [0.400, 0.607] | |
| chroma x0.8 | 0.467 [0.368, 0.569] | 0.500 [0.396, 0.601] | 0.779 [0.698, 0.856] |
| chroma x0.67 | 0.552 [0.453, 0.654] | | |
| snap x0.8 | 0.484 [0.381, 0.583] | | |

Prompt following is unchanged at x0.8: R@1 0.953, cos fake-real +0.019. The minimum near x0.8
matches the measured 1.49x excess, and x0.67 overshoots. The sampler now has `CHROMA` (an
output scale) and `RESCALE` (Lin et al.'s guided-v rescale, the fix aimed at the cause). Both
default to off.

**What the named-stats critic still sees at x0.8 (0.779):**

* *Colour count.* DDO r1 used k = 16 against the reals' median 25 (AUC 0.311). `NCOL=prompt`
  closes this, and it was not on for that bench.
* *Luminance high-frequency energy.* The fakes have 0.094 against 0.143 (AUC 0.370; paired
  -0.042 [-0.069, -0.011]). This is the diffusion high-frequency deficit that
  [Ricker et al. 2022](https://arxiv.org/abs/2210.14571) and
  [Corvi et al. 2023](https://arxiv.org/abs/2211.00680) measure in photos: an MSE objective
  under-weights high frequencies.
* *Soft share.* The fakes have 0.25 against 0.10. These are small colour steps, the ramps of
  near-identical colours. Under EMA30 `NCOL=prompt` it was 0.53, so DDO already halved it.

This is a third critic, stronger than the two the goal names. It belongs with TODO 165's final
exam: held out, never trained against.
