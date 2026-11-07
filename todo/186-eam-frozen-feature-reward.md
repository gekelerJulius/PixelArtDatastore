# 186. Efficient adjoint matching on a frozen-feature reward, from the distilled LoRA

* **Status quo** - the 56h EMA at 3 / 6 reads pixel_ens 0.651, SigLIP 0.636, DINO C2ST 0.925, R@1 0.375
  (todo/185). Every route that moved the LoRA by a critic failed, and each failure had one of two causes. Either
  the gradient was a surrogate (the pull, todo/180: four cuts), or the reward had a bad shape (scratch critics give
  adversarial gradients, and a caption-agnostic pooled head drops the prompt: DG, todo/185).
  docs/generation/rereading-the-last-results.md has the re-read.
* **Improvement** - DRL's reward (arXiv 2606.19162) is a linear head on frozen features, fitted on training reals
  against base draws. Its terms are pooled SigLIP, a projection term e(c).phi with e(c) the caption's SigLIP text
  vector, and DINOv2-S layers 3/6/9/12 with random Fourier features. That reward is optimised with EAM (arXiv
  2605.11480): X1 from a 10-step no-grad ODE of the current LoRA (on-policy), X_t = noised X1, and a closed-form regression target. EAM
  does not differentiate the sampler, needs no VJP through the 3B model, and costs one base forward plus one reward
  gradient per sample. `probes/feature_moments.py` bounds one round. Matching the mean leaves SigLIP at chance (RBF
  0.545 [0.474, 0.618]) and DINO at RBF 0.743, so DINO needs the RFF terms or rounds.
  **Yardstick:** a refit head on the new draws (not the trained one) loses separation, and so do the held-out judges.
  Those judges are RBF/kNN SigLIP, DINOv2-B, pixel_ens and a fresh convnext critic. Each must fall with a CI, and R@1
  must hold within its CI. A linear SigLIP C2ST is no longer a judge once SigLIP is in the reward.
* **Code ready** - no. The parts exist: `distill.Teacher`'s park and swap (for the frozen base velocity), bench.py,
  dino_c2st, prompt_clip and feature_moments. To write: the reward fit (CPU, sklearn), and `pad/gen/eam.py`, which
  needs the X1 buffer, the closed-form adjoint in Iris's t convention, and EAM's weighting.
* **Time** - 1 h for the reward fit, CPU. Its gate is out-of-fold AUC on each term, plus best-of-8 picks moving the
  held-out judges. Then a half-day to write eam.py, a 1 h card smoke, and 3-4 h per round. Gated on the distillation
  (scratchpad/distill.sh) reaching the teacher within CI. Otherwise the base is the guided velocity, at three
  forwards per X1 step.

## What their code does (github.com/swswss/EAM, `train_eam.py`), and what carries over

**The target is one line, and it is in our convention already.** SD3's transformer predicts v = eps - x with
x_sigma = (1 - sigma) x + sigma eps, which is Iris's (`dpo._mse`'s target is eps - x). So their t is 1 - t_iris and
nothing else changes. Once the paper's adjoint, Tweedie score and terminal cost are expanded, the code regresses the
LoRA's velocity at (x_t, t) onto

    target = (2c-1) t^2 / D * v_base(x_t)  +  (1-t)^2 / D * (eps - x1)  -  eps_scale * (2c-1) t (1-t) / D * eps
             -  min((1-t)^0.9 / max(t, 0.02)^1.5, 100) * lambda * grad r(x1),        D = 2c t^2 - 2t + 1

with each sample's squared error weighted by max(t, 0.02)^1.5 / (1-t)^0.9. At c = 1 the first two weights sum to 1.
The target is a blend of flow matching on the policy's own sample (eps - x1) near noise and the frozen base's
velocity near data, which is the KL leash, minus the reward push. Nothing else is in it: no adjoint integral, no
backward pass beyond grad r. x1 is drawn **on-policy** (LoRA on), with a deterministic DPM-Solver-2 at 10 NFE and
no CFG. v_base is the same transformer with the adapter disabled. Each x1 is used once, at one t.

**The shipped defaults are not the paper's.** The paper reports C = 0.51 with the eps term (its Table 4: 0.501 ->
22.53, 0.51 -> 23.16, 1.0 -> 21.97, "C >= 1 makes the eps term dominant and destabilises"). The released scripts
run `--c 1 --eps_scale 0`, "empirically better since it does not involve stochasticity". With the eps term gone,
c = 1 is the stronger leash: v_base weighs 0.5 at t = 0.5, against 0.02 at c = 0.51. Start from the shipped
setting, which is c = 1 with eps off. c = 0.51 is the second arm, only if the first moves too slowly.

**Settings to copy as they are:**
* t from the training schedule's 1000-step sigma grid, stratified: half the batch from the noisy 60% of the sorted
  grid, half from the clean 40%. Use Iris's grid (`iris.SHIFT_TRAIN` 4.0, where theirs is SD3's 3.0).
* The coefficients in fp64, with t clamped at 0.02 and coeff_r clamped at 100.
* AdamW at lr 1e-4, betas (0.9, 0.999), weight decay 1e-4, grad clip 1.0, bf16 autocast.
* LoRA r 32 / alpha 64 on the attention projections only. Ours is a rank-64 LoRA trained from the distilled
  student, so we keep ours. Their rank ablation (Table 9) improves 16 -> 32 -> 64, so 64 is not a risk.
* 128 samples per optimizer step (8 x 16 accumulation per GPU). There is no gradient sync, so the saved rank-0
  adapter saw a quarter of the 25k prompts: about 98 optimizer steps, 12.5k samples. Checkpoints come every 2
  steps from iter 300, so the run is chosen by its eval curve, not by a fixed end.

**What does not carry over:**
* **The reward scale.** Their lambda = 2000 x raw PickScore (= 100 cos), about 2e5 per unit of cosine, which is
  reward maximisation stopped early by a short schedule, not a tilt anyone means literally. Our reward is a
  density-ratio logit, so DRL's scale is the one that applies: lambda = 1 is the exact tilt to the data, and their
  lambda* sweep was {1, 5, 10, 20, 40}. Larger lambda needed an R1 penalty on the head for stability (DRL § I.1).
  The calibration is a 64-sample measure before booking the run: the norm of coeff_r lambda grad r against the
  norm of the rest of the target, per t bin.
* **The reward head.** Copy DRL's head, not EAM's scorers: a Miyato projection head D(x, y) = phi(h(x)) +
  <h(x), e(y)> + b(y), h linear to 512 dims, logistic loss + R1, early-stopped on a held-out split. Here e(y) is
  the caption's SigLIP text vector in place of a learned class embedding.
* **The preprocessing inside grad r.** They resize to 224 with antialiased bicubic. Pixel art enlarges by an
  integer with NEAREST (CLAUDE.md); NEAREST's gradient is a block sum, so this stays differentiable. There is no VAE
  either, since Iris is a pixel model and x1 is the image.
* **The finish and projection.** x1 is the raw ODE output, so the regression stays on the model's own flow. The
  reward reads it raw, or finished with a straight-through finish (one cut at the terminal, in place of the
  pull's four).
* **The schedule length on our card.** At about 0.27 s per 128 px forward, one sample costs about 4 s: 10 NFE plus
  the grad step and v_base. Their 12.5k samples would be about 14 h. AM's paper found four t per trajectory better
  than one, and that cuts the sampling share. DRL also buffers (5 epochs per refresh). So the smoke run is 1-2k
  samples at 4 t each, judged on its eval curve.

Before any card time, test the target on a 2-D Gaussian toy: a linear-reward tilt of a Gaussian has a closed form,
and the test asserts that the trained velocity's endpoint mean moves by lambda Sigma w.
