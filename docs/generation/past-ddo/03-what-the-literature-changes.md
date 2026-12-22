# What the literature changes

previous: [What the pixel critic was reading: saturation](02-what-the-pixel-critic-was-reading-saturation.md) · part of
[Past DDO: what the critics read, what the literature adds, and the next steps per outcome](../past-ddo.md) · next:
[bench256: the n = 64 pass did not repeat (2026-10-22)](04-bench256-the-n-64-pass-did-not-repeat-2026-10-22.md)

**DDO itself** ([Zheng et al. 2025](https://arxiv.org/abs/2503.01103), appendix):

* *Sample size.* The paper draws 50k reference samples per round; we draw 512. Round 2's d_fake
  sat at -11 to -16 for most of the hour, while d_real stayed near -0.3 to -3. A
  likelihood-ratio discriminator that pushes 512 fixed fakes that far may be memorising them
  rather than learning "fake". *Check (minutes):* compute d on fakes held out of training. If
  they score near 0 while the trained fakes sit at -10, the fix is more fakes per round, which
  costs card time linearly.
* *Precision.* The paper disables mixed precision for diffusion DDO ("numerical precision is
  critical for the DDO loss"). Ours runs bf16 at tau = 1e-3, so a forward error of 1e-3 in the
  MSE difference is a full logit. *Check (minutes):* the same batch's Delta in bf16 and in fp32
  on round 2's weights. If the noise is a sizeable fraction of tau, the reference forward and
  the loss go to fp32.
  *Measured:* |d_bf16 - d_fp32| p50 0.05, max 0.17, on 32 rows whose fp32 |d| is 0.41. Every
  sign agrees, so bf16 stays (`probes/ddo_check.py`).
* *Schedule and selection.* The paper runs 12-28 self-play rounds on diffusion, raises the
  noise-level spread and lowers the LR in later rounds, and keeps the best checkpoint by FID each
  round. Ours: keep the round with the best bench, and lower the LR once a round's gain falls
  inside the CI.
* *Knobs.* Varying alpha at fixed beta behaves like varying beta, so one grid axis is enough.
  On VAR, larger alpha improved guidance-free FID and could hurt CFG. That is our round 1, where
  CFG 1 went past the reals' detail while CFG 3 landed on it.

**Self-consuming loops** ([Alemohammad et al. 2023](https://arxiv.org/abs/2307.01850);
[Shumailov et al., Nature 2024](https://www.nature.com/articles/s41586-024-07566-y)): training on
your own samples collapses diversity unless fresh real data enters every generation. DDO's
real-side term is that fresh data. Its fakes are still our own samples, though, and the bench has
no diversity number. *Add:* precision / recall / density / coverage
([Kynkäänniemi et al. 2019](https://arxiv.org/abs/1904.06991);
[Naeem et al. 2020](https://arxiv.org/abs/2002.09797); `prdc` on PyPI) on SigLIP vectors at
n = 256, with a real-vs-real control, read every round. A recall drop is the collapse signal, and
it shows before the critics move.

**Memorisation** ([Somepalli et al. 2023](https://arxiv.org/abs/2305.20086);
[Carlini et al. 2023](https://arxiv.org/abs/2301.13188)): text-conditioned models replicate far
more than unconditional ones, and duplicated captions drive it. bench256 draws 192 of its prompts
from training captions, so a memorising model would pass by copying. `prompt_follow.py` already
prints the trained-on against held-out own-real cosine gap. A gap whose CI excludes 0 means the
192 cannot certify, and the n = 64 held-out rows carry the verdict.

**Discriminator guidance** ([Kim et al., ICML 2023](https://arxiv.org/abs/2211.17091)): a
discriminator trained on noisy real and generated samples, after the score model is frozen,
corrects the score toward the data. It reached FID 1.83 and recall 0.64 on ImageNet 256 against
validation's 1.68 and 0.66. It is the inference-time version of what DDO trains in, and it
needs no generator gradient. The guiding discriminator must not be the scoring critic, or the
bench measures its own training signal: different architecture, different features, held-out
critics untouched.

**Adversarial post-training.** [APT](https://arxiv.org/abs/2501.08316) and
[ADT](https://arxiv.org/abs/2504.11423) tune a pretrained DiT against real data. ADT keeps the
diffusion loss "to prevent discriminator hacking" and uses a frozen-backbone discriminator
(DINOv2 with light heads, the [ADD](https://arxiv.org/abs/2311.17042) design). This is TODO 166
without the distillation: multi-step, diffusion loss kept. It is the next rung if DDO stalls.

**RL with a realism reward** ([DiffusionNFT](https://arxiv.org/abs/2509.16117), forward-process
and CFG-free, reported 25x Flow-GRPO's efficiency): proxy rewards are over-optimised. Gold
reward rises, then falls ([Gao et al. 2023](https://arxiv.org/abs/2210.10760)), and in diffusion
RL quality and diversity fall while the proxy climbs
([GARDO](https://arxiv.org/abs/2512.24138)). If a discriminator is ever a reward, it must be
re-fitted each round and scored by critics it never saw. It sits below DDO and discriminator
guidance.

**High-frequency loss weighting.** A positively weighted squared error in any orthonormal basis,
Fourier included, has the same minimiser as plain MSE: the conditional mean. So frequency-weighted
flow losses ([FourierFlow](https://arxiv.org/abs/2506.00862); the 2026 spectral-loss preprints)
reallocate capacity without fighting MSE, as `T_MU` does across t. They are a candidate for the
high-frequency luminance deficit. That deficit is a texture statistic, though, and DDO already
moved it (0.079 to 0.094), so rounds are the cheaper test first.

**Dithering.** Pixel-art practice favours the checkerboard and small ordered patterns over error
diffusion. Every editor ships a checker brush, and Bayer matrices are the larger-gradient form
([Pixel Parmesan](https://pixelparmesan.com/dithering-for-pixel-artists);
[pixnote](https://pixnote.net/en/learn/dithering)). Artists also warn against dither as texture
noise. Round 1 drew ordered checker in skies unprompted. Generative halftoning exists
([CDH, NeurIPS
2022](https://proceedings.neurips.cc/paper_files/paper/2022/file/2492288f6878e6f99124b362604e58f5-Paper-Conference.pdf)),
but it is for binary print and does not carry over. The cheap lever is the projection's existing
`dith` arm (ordered between the two nearest palette colours), turned on only when the prompt
asks.

**Pixel-art generation papers** ([PixDiff-PIG
2025](https://www.researchgate.net/publication/398825200_PixDiff-PIG_Palette-Informed_Diffusion_for_Pixel_Art_Generation);
[SD-πXL](https://arxiv.org/abs/2410.06236)) use k-means palettes in Oklab, as we do. None
reports a realism C2ST or handles dithering, so there is no published bar to beat.
