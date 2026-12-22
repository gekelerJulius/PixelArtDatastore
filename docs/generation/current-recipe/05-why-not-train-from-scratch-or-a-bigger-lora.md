# Why not train from scratch, or a bigger LoRA?

previous: [Does Potts flatten the drawing? (measured
2026-10-23)](04-does-potts-flatten-the-drawing-measured-2026-10-23.md) · part of [The current recipe: data, model, loss,
sampler, and what is still wrong (2026-10-23)](../current-recipe.md)

**From scratch removes the wrong prior by construction, and pays for it in content.** A model that
has only seen pixel art cannot have a vector-illustration prior, and our canvases are small: a
128 px sprite at its native grid is a few hundred to a thousand tokens. A sixteenth of what Iris
processes at x4. The design exists (TODO 157, [sprite-model.md](../sprite-model.md)): a 200-400M
pixel-space transformer at native resolution, x-prediction, REPA/REG against a frozen encoder for
semantics, trained broad on the 5.86M gated pool and annealed on the 4s and 5s. What Iris gives us
that a scratch model must learn from our captions alone is *what things are*. Prompt following is
at the reals' level now (R@1 0.938), and a scratch model starts at zero there. Published cheap
text-to-image recipes are days on 8 H100s, which is weeks of a 4070. TODO 157's kill-gate is the
"lightweight variant first" check: two shapes, s/step and memory, and the loss at equal wall-clock,
in about 2 h of card. It is worth booking as soon as the card frees, because it prices the
alternative instead of arguing about it.

**The middle path is to wash the prior out with volume.** W has seen under one epoch of 26,218
images, 0.5% of the gated pool, so the prior has barely been asked to move. In order:

1. The 6 h long run: does SigLIP keep falling with training? If it does, the prior is being
   overridden and nothing structural is needed yet.
2. More data: continue on pref >= 3.5 (72k) or a broad sprite-sized slice, then anneal back on the
   4s. This is the continued-pretraining version of TODO 157's curriculum, on a base that already
   knows the concepts.
3. More capacity: rank 256 warm-started from W (the extra directions start at zero output, so step 0
   is W exactly), then unfreezing the final blocks (TODO 164). It was demoted because the model's
   denoising of *real* inputs matches the reals' detail at low t. The gap now sits at high t, where
   that test said nothing, so it is back on the list behind T_MU.

**Why the LoRA trains at batch 1, and why that is not the limit** (2026-10-23). Iris-3B's weights are
~6 GB in bf16, and a 1,792-token scene takes ~10 of the 12 GB at batch 1 (2,304 OOM'd, § 14jr). Every
image also has its own native shape, so a batch needs buckets. A bigger batch would not buy much: on a
big scene the card already reads 97-100% at batch 1, so images per hour would barely move. The gradient
noise a batch averages is free through accumulation. Only small images leave the card idle. The limit
is the rate, ~2.1 steps/s or ~7,500 images an hour, so a 1 h arm sees 15% of the 51,048 scenes and the
4 h run under one epoch.

**A small model is the compute lever, and capacity is not its risk.** Cost per image scales with
parameters x tokens. A 300M student has 1/10 Iris's parameters, and at the native grid it sees 1/K² of
the pixels (1/4 at K 2), so it gets ~40x the images per hour at batches of 32+. JiT-B (131M) models
ImageNet, which is broader than pixel art. The risks are content (Iris's prompt following, R@1 0.938,
starts at zero), composition from ~51k scenes, and total compute. The native grid also gives the
student `GRIDLOSS` by construction. TODO 157's kill-gate (`chain_gate.sh`, ~2.5 h, queued behind
`chain_scene5.sh`) prices it: s/step, memory and loss at equal wall-clock for PixelU at two sizes x
two patches, plus a DINOv2-S REPA arm.

**Distilling Iris into the student keeps most of the lever if it is distilled at high t only.**

| what transfers | how | cost | keeps the rate |
|---|---|---|---|
| language | Iris's frozen text encoder, captions embedded once | ~0 | yes |
| what things are | REPA/REG to a frozen encoder's features of the clean image (`emb_image` is stored corpus-wide) | ~0 | yes |
| layout and concepts | at high t, the target is mixed toward Iris-LoRA's x0 for the same x_t | one Iris forward per distilled step (~1/3 of a LoRA step) | mostly, at ~30% of steps distilled |
| synthetic data | train on Iris samples | ~10 img/min, 100k = ~160 h | no |
| a pruned Iris | keep some of its blocks | >1B params on the same tokens | no |

At high t a real image is one noisy draw of the posterior mean the loss asks for, and Iris's x0 is a
lower-variance estimate of the same mean. That is where Iris's composition and concepts live. Below it
the student learns the pixels, palette and dithering from reals only, which is where Iris carries the
photo prior and the speckle. The student's native x_t is avg_pool of Iris's display x_t, whose noise is
t/K, so a teacher step maps to the student's t' of equal SNR, and the target is avg_pool of Iris's x0.
One caveat: Iris's own big scenes are flat too (W untrained reads Lrange 0.69 against the reals' 0.81
big), so the teacher term is mixed with the real target rather than replacing it. It is the arm after
the gate, against the gate's from-scratch student at equal wall-clock, and is built only if the gate
says a student learns at all.

**The teacher's weight per t is measured, not chosen** (the owner, 2026-10-23: Iris's low-level
composition is not pixel art's either). The teacher is Iris-LoRA, already adapted, and a real x0 is the
posterior mean plus irreducible noise of known size (CSFlow's r, `probes/loss_bands.py`). So per t bin
on held-out scenes, Iris-LoRA's x0 error minus that noise is its bias at that t. The distillation weight
is the share of the student's error that the teacher's bias does not explain, and it falls to 0 at any
t where the student's own held-out loss drops below the teacher's. Where the domain gap is, the reals
win by construction, and the high-t cutoff follows from that, not from a guess. The same caution
applies to REPA's encoder: DINOv2 has never seen pixel art, and SigLIP2 is the eval's discriminator,
so aligning to it would grade the student on its own target.

Coded (2026-10-23): `probes/iris_teacher.py` measures L_T, V and w per student t on scene128 through
the exact bridge (`bias.json`); `probes/iris_kd_cache.py` stores Iris-LoRA's pooled x0 for each training
image at a seeded t in [0.5, 0.98], biggest first, so it pays the teacher once instead of per step;
and `probes/student.py` with `KD=<cache>` makes `KD_P` (0.3) of its batches from those draws: the same t
and noise, and the target (1 - w) real + w Iris, where w comes from its own latest held-out eval and
is 0 at any t where it already beats the teacher.

**Measured (`scratchpad/iris_teacher/bias.json`, 2026-10-23): w is 1 from t 0.3 up and 0.75 at t 0.1, but
the variance behind it is an upper bound, not a value.** The first V treated the posterior as Gaussian. It
came out above L_T at every t (0.059 against 0.019 at t 0.5), which is impossible because L_T = B + V, so it
gave w = 1 everywhere and said nothing. Tweedie's V uses the trace of the denoiser's Jacobian, from a
Rademacher probe and a central difference. It is lower, but still above L_T from t 0.3 up:

| t | L_T | V (δ 0.05 t) | V (δ 0.2 t) |
|---|---|---|---|
| 0.1 | 0.0015 | 0.0011 | 0.0012 |
| 0.5 | 0.0188 | 0.0236 | 0.0321 |
| 0.7 | 0.0416 | 0.0583 | 0.1039 |
| 0.95 | 0.140 | 0.294 | 0.344 |

The value grows with δ, and doubles with it at t 0.7. So the finite difference has not converged, and a
smaller δ reads lower. bf16 puts a floor under δ. Tweedie also holds only for the exact posterior mean,
which a LoRA is not. What the measurement can say is that V ≲ L_T at high t, so most of Iris's error there
cannot be removed by any denoiser, and w ≈ 1 is the right side. That is the "high t only" the plan
assumed. The cache's t range of [0.5, 0.98] keeps the term where this holds, and the student's own eval
zeroes w wherever it beats the teacher. The first KD arm did not run: the cache crashed on an
import-time assert in iris_caption at `IRIS_K=2`, now moved into `train()`. `student/all_kd` therefore trained
with no cached draws and is the no-KD baseline, and `chain_kd2.sh` is the arm against it.

**What decides between them:** if SigLIP plateaus around 0.8 while the eval loss is still falling,
the LoRA is learning without moving the look, which points at capacity (3), then at scratch. If
both plateau together, the data is exhausted, which points at (2).
