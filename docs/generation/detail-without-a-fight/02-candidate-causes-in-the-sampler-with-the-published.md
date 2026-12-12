# Candidate causes in the sampler, with the published fix for each

previous: [The problem, checked](01-the-problem-checked.md) · part of [Detail without a fight: where the Iris LoRA loses
it, and losses that agree with MSE](../detail-without-a-fight.md) · next: [Losses that agree with
MSE](03-losses-that-agree-with-mse.md)

1. **Guidance simplifies the composition.** Guidance at high noise costs
   diversity and pushes towards a template. Guidance at low noise adds
   little. Limiting it to a middle interval set ImageNet-512's record FID
   (1.81 -> 1.40) and helped SDXL ([Kynkäänniemi et al. 2024]). Fakes with
   more background and bigger blobs are what template-seeking would look
   like.
   - *Fix, free:* `FlowDPMSolver` already takes `cfg_interval`. EDM2's
     interval sigma in (0.28, 5.42] is t in (0.22, 0.84).
   - *Others:* APG removes CFG's parallel component, which drives
     oversaturation ([Sadat et al. 2024]). CFG-Zero* zeroes the first steps
     and fits the scale; it helps most on underfit flows ([Fan et al. 2025]).
   - Autoguidance guides with a weaker copy of the model and keeps variation
     where CFG removes it ([Karras et al. 2024]).
   - *Caveats:* the guide must differ from the main model only in "being
     worse", not in data, and good rules for choosing it are open. AutoLoRA
     applies the idea to LoRAs ([AutoLoRA]). Our guide `iris_x0_map/s3600`
     is the main model's parent on the same data, which fits.
2. **The per-step projection commits a mean to flat regions.** Hard
   projections at intermediate steps knock x_t off the noisy-data manifold,
   and the error compounds ([Chung et al. 2022, MCG]). Projecting only the
   clean estimate is the milder form, and that is ours. It still snaps a
   *mean* to 16 colours inside the window where detail is decided.
   - *Fix:* project later (T_FIT <= 0.2), or only at the end with the
     refiner (`pix_render`, TODO 163).
   - chain-r's snap-vs-pal pair measures it.
3. **Exposure bias.** The network never saw its own x_t in training, and the
   ladder used reals', so a sampling-only drift is invisible to it. The
   mismatch compounds over the chain ([Ning et al. 2023], [Li et al. 2023,
   time-shift], [MixFlow 2025]).
   - *Fixes:* epsilon scaling or time-shift at sampling (free), input
     perturbation in training. DDO and DiffusionNFT (below) also train on
     the model's own samples, which addresses this at the root.
   - § 14jx's eta result (stochastic sampling *lowered* detail) fits a
     drifted field better than an accurate one. With an accurate field,
     fresh noise should cost nothing.
4. **Which half of the trajectory loses it?** The cheap test is SDEdit from
   real: noise each bench real to t0 = 0.3 / 0.5 / 0.7 and sample down.
   - Detail recovered from 0.3 but not from 0.7 means composition is decided
     flat at high t (cause 1).
   - Detail lost even from 0.3 means the low-t field or the projection
     (cause 2 or 3).
