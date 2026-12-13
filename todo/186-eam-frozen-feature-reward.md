# 186. Efficient adjoint matching on a frozen-feature reward, from the guided teacher

* **Status quo** - the 56h EMA at 3 / 6 reads pixel_ens 0.651, SigLIP 0.636, DINO C2ST 0.925, R@1 0.375
  (todo/185). Every route that moved the LoRA by a critic failed, and each failure had one of two causes. Either
  the gradient was a surrogate (the pull, todo/180: four cuts), or the reward had a bad shape (scratch critics give
  adversarial gradients, and a caption-agnostic pooled head drops the prompt: DG, todo/185).
  docs/generation/rereading-the-last-results.md has the re-read.
* **Improvement** - DRL's reward (arXiv 2606.19162) is a linear head on frozen features, fitted on training reals
  against base draws. Its terms are pooled SigLIP, a projection term e(c).phi with e(c) the caption's SigLIP text
  vector, and DINOv2-S layers 3/6/9/12 with random Fourier features. That reward is optimised with EAM (arXiv
  2605.11480): X1 from a 10-step no-grad ODE of the current LoRA (on-policy), X_t = noised X1, and a closed-form
  regression target. EAM
  does not differentiate the sampler, needs no VJP through the 3B model, and costs one base forward plus one reward
  gradient per sample. `probes/feature_moments.py` bounds one round. Matching the mean leaves SigLIP at chance (RBF
  0.545 [0.474, 0.618]) and DINO at RBF 0.743, so DINO needs the RFF terms or rounds.
  **Yardstick:** a refit head on the new draws (not the trained one) loses separation, and so do the held-out judges.
  Those judges are RBF/kNN SigLIP, DINOv2-B, pixel_ens and a fresh convnext critic. Each must fall with a CI, and R@1
  must hold within its CI. A linear SigLIP C2ST is no longer a judge once SigLIP is in the reward.
* **Code ready** - yes, apart from the full head: `pad gen-eam pad/gen/recipes/eam.toml` (`pad/gen/eam_train.py`) on
  `eam.target` (tilt coefficient, toy below), and the reward head (`pad/gen/reward.py`, `pad gen-reward`,
  scratchpad/reward_fit.sh, whose 2,048 draws finished 2026-11-08 09:48). Decisions taken since the plan:
  * **The base is the teacher at deploy's 3 / 6, not the student.** The distillation missed its gate (+0.15 on both
    realism C2STs, rereading-the-last-results.md). The policy is the guided LoRA, which starts as the teacher.
    v_base is the teacher's guided velocity (`distill.Teacher`'s swap), and the head's fakes are the teacher's draws,
    so lam = 1 is still "tilt to the data". Only the caption row carries a gradient; its target is
    c + (tgt - v) / style_cfg.
  * **x1 is deploy's projected sampler at 10 steps, not raw.** The head was fitted on finished-grid images and has
    never seen an off-grid one, so its gradient on raw ODE output answers a question it was never asked. The cost is
    that (eps - x1) teaches the projection, which is the "projected arm" below, taken first.
  * **The mismatched real is a pairwise term**, softplus(l_mis - l_real), not a third BCE class. As a class it taught
    the image terms to mark reals down: on 512 draws the full head was 0.838 fake AUC against 0.889 for SigLIP+DINO
    alone. Pairwise, it is 0.980 fake / 0.829 mismatch, and 205 -> 410 train draws still helped
    (scratchpad/part_fit.py).
  * **(eps - x1) is replaced by the policy's own velocity (`eam.target`'s self_v).** `probes/eam_snr.py` (512-draw
    head, 32 x1 x 4 t, at init) split each sample's LoRA gradient into the reward term's share and the rest. As
    shipped, the reward's mean gradient was 0.10 against 385 of per-sample noise and a drift of 40: **14.7M x1 a step**
    to see the reward, and a 128-x1 step would have been noise plus a projection pull 400x the reward. With self_v the
    noise is 0.97 and the drift ~0, so **N* = 84 x1**: 128 a step puts the reward ~1.2 sigma above the step's noise.
    The price is the fixed point: the toy settles 0.11 off the tilt on an anisotropic Gaussian (cos 0.98), exact on an
    isotropic one, because the dropped term is what carries the reward through the data's covariance. The cost-optimal
    n_t is 7.6, but noise per second at 4 is within 6% of it, so n_t stays 4.
* **Time** - measured on 16-x1 smokes (2026-11-08): 4 s an x1 at 128^2, 17 s at 288^2, 35 s at 336x496, ~12 s
  mean, ~8 GB peak. Batching the n_t states did not change it. So a 128-x1 step is ~21 min and the 100-step run is
  ~35 h, against the 4-14 h planned. The two 500-x1 smokes are ~1.7 h each. On the teacher's own draws r is about
  -2.9 to -4.4, and the reward term is 0.6-1% of the target's norm at clean t and 0.2-0.4% at noisy t, so lam = 1 is
  a gentle tilt and the smoke reads whether it moves anything at 500 x1 before lam is raised.

## Result (2026-11-08): the head's input gradient is adversarial, so EAM on it is dead in pixel space

**The probe** is `probes/head_adversarial.py`, on 8 student draws whose mean r is -7.36. 86% of grad r's energy is
finer than 4x4 blocks. A step along it at RMS **2/255**, which cannot be seen, raises r by **+10.8**. That is the whole
gap between the student and the reals. After the finish (snap + Potts) the gain is +1.3 at most. A 4x4 low-pass of the
gradient (+6.4 raw / +1.3 finished) and an EOT mean over pixel rolls (+8.3 / +1.8) do not fix it. The reward
can therefore be raised by noise that the finish then erases. Every gradient-of-head run behaved as that predicts:
* **Student EAM, every weight, 32 x1 a step** (seamf5, 2.5 h): pixel_ens **+0.042** [+0.009, +0.075] worse
  finished and +0.062 raw. KID +0.011 [+0.004, +0.022] worse. The head's own r on bench draws was -0.19
  [-0.70, +0.30]. By eye there was more contrast and saturation, and some speckles.
* **Sign check** (lam +50 against -50, same prompt order): the sign steers r over the first ~15 updates (-8.2 against
  -12.5), then both fall. The damage outweighs the steering.
* **Iris EAM PoC** (1 h, 3 updates at ~4 an hour): SigLIP -0.015 [-0.031, -0.002], pixel n.s. At that rate it is
  not worth booking.
Not booked: the 35 h Iris run. **Next** is gradient-free use of the same head, which ranks fakes at AUC 1.0. A rank
cannot be gamed by imperceptible noise. The gate is best-of-n by r on the 16 bench seeds (scratchpad/bon_head.sh),
then rejection-sampling self-training on the student if it moves pixel/SigLIP/KID.

**Both followed up in todo/189.** Best-of-16 by r passes (SigLIP -0.045, KID -0.043, R@1 +0.172, null flat), and
RAFT round 1 is running. The gradient taken through a soft palette snap (`probes/head_palette_attack.py`) survives the
snap and is still adversarial: +48 r from swapping half the pixels into speckle, where random swaps cost -5.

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
* LoRA r 32 / alpha 64 on the attention projections only. Ours is the teacher's rank-64 LoRA, so we keep
  ours. Their rank ablation (Table 9) improves 16 -> 32 -> 64, so 64 is not a risk.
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

**The toy (done, `tests/test_gen_eam.py`, `pad/gen/eam.py`): the shipped reward coefficient is not a tilt.** A linear
reward tilts N(0, S) to N(lam S w, S); the target is regressed on-policy from the exact base velocity, at c = 1:

| reward coefficient | iso target (0.50, -0.30), after 300 / 1000 / 2000 rounds | S = [[1, .5], [.5, 2]], target (0.35, -0.35) |
|---|---|---|
| code, (1-s)^0.9 / s^1.5 <= 100 | (3.3, -2.9) / (7.9, -6.4) / (12.0, -9.2), still climbing | (2.7, -3.2) / (6.1, -7.5) / (9.0, -11.1) |
| paper's exact (1-s)/s exp(int D), with the code's other terms | (1.50, -0.92), stable | (1.18, -1.01), stable |
| **tilt: (2c-1) s^2 (1-s) / (D Q)** | **(0.49, -0.30) / (0.53, -0.31) / (0.46, -0.31)** | (0.40, -0.34) / (0.44, -0.32) / (0.38, -0.32) |

The paper calls (1-s)^0.9 / s^1.5 a stability rescale (§ 3.3, "practical implementation"). It has no fixed point:
the drawn mean walks past the tilt in proportion to the rounds, so the code is reward ascent stopped by its short
schedule, which is what their lambda = 2000 x PickScore already said. On a density-ratio reward that is the
over-optimisation this plan exists to avoid. The paper's exact coefficient lands 3x past, because eq. 21 reuses x_t
in the Tweedie score and biases the base / self terms. The tilt coefficient is the one whose fixed point under those
same terms is lam S w on an isotropic Gaussian (Q = s^2 + (1-s)^2), and it is 0.05-0.08 off on an anisotropic
one. **So eam.target defaults to it, and lam = 1 keeps its meaning: match the data.** At c = 0.51 (eps off) the
same coefficient is 0.1 off after 2,000 rounds on both, which is the slower convergence of a weaker leash. That is
a point for c = 1 before the smoke, and the smoke still runs both. The code's coefficient stays behind
`coeff="code"` as the third arm, only if the tilt moves too slowly to read at 500 x1.

## Where the paper and the code disagree, and what we run

The code's own comment says the reported models were trained the code's way (no gradient sync, 128 per adapter
step), which the paper describes as "effective batch 512". Where the two disagree, the code is therefore the better
account of what produced the numbers, so it is the default. Each row below says why it is kept, or how the
difference is tested.

| | paper | code | we run | why |
|---|---|---|---|---|
| C and the eps term | C = 0.51, eps term on (Table 4: 0.51 is 23.16, 1.0 is 21.97) | c = 1, `eps_scale 0` ("better, no stochasticity") | **both, as a matched smoke** | It is the largest knob either source reports (1.2 PickScore), and the two settings make different bets. 0.51 is mostly self-flow-matching near noise, the more exploration; c = 1 has the stronger leash to the base. Ours is a density-ratio reward that is easy to over-optimise, so the leash may matter more here than for PickScore. Arms: 500 x1 each (about 1 h of card apiece), the same seeds and prompts. Judge on the refit head's AUC and the held-out judges at matched samples, then on stability (loss spikes, R@1). The winner takes the full run. If they tie within CI, keep c = 1 (the code). |
| NFE for x1 | 10 | 40 (single-reward script), 10 (multi) | **the smallest of {10, 20, 40} within CI of 40** | Cheap to settle with no training. Draw the bench prompts with the guided teacher at 10, 20 and 40 steps (deploy's sampler, about 6 to 23 min each), then run bench.py, dino_c2st and prompt_clip. The theory tilts the distribution the solver actually draws, so if 10 steps lose the grid or palette, the tilt is aimed at the solver's error. Their SANA ablation also rises 5 -> 10 -> 20 (23.15 / 23.30 / 23.41). |
| t distribution | t ~ U[0, 1] (Algorithm 1) | stratified 50/50 over the noisy 60% and clean 40% of the scheduler's shifted 1000-step grid | **code, on Iris's grid (shift 4.0)** | Testing it means two training runs, so it is not cheap. The shifted grid is the t distribution the model was trained under, and stratifying guarantees every batch covers both the reward-heavy clean end and the leash-heavy noisy end. |
| batch per optimizer step | 512 (synced, as described) | 128 per adapter | **code, 128** | One card makes this the only feasible choice anyway: 512 is about 34 min a step. |
| run length | 1 epoch (about 49 steps at 512) | 2 epochs (about 98 steps at 128, 12.5k samples), checkpoints every 2 steps from iter 300, picked by eval | **code's length as the plan, our clock as the rule** | CLAUDE.md's 30-minute last.pt / best.pt, with best judged on the refit-head AUC. The run keeps going while the held-out judges improve (owner's rule), so neither number is a stop. |
| t clamp 0.02, coeff_r <= 100, fp64 coefficients, wd 1e-4, grad clip 1.0 | not stated | as listed | **code** | The paper is silent on these, and they are the code's numerical guards. |

Two choices are ours, because neither source makes them for a model like Iris:

* **x1 at four t values, against one.** The code uses each x1 once. AM's paper found four states per trajectory
  better, and here x1 is about 70% of a sample's cost. Testing it is cheap, with no training. On 64 x1, compare
  the LoRA gradient from 1 t per x1 and from 4 against a 16-t reference, as cosine to the reference per second
  of card. Take 4 if it is at least as good per second.
* **Raw against projected x1.** The deploy sampler projects onto the grid and palette. The regression's (eps - x1)
  term teaches the model to land on whatever x1 is, so a projected x1 would distil the projection into the
  weights. That is attractive, but it moves the tilt off the model's own distribution. Taken: x1 is projected (see Code
  ready), because the head
  never saw an off-grid image. Raw x1 is the third arm, if the projected one moves the judges.

**Order.**
1. ~~The 2-D Gaussian toy~~: done, above; it changed the reward coefficient.
2. ~~The trainer~~: done. The reward fit is drawing (scratchpad/reward_fit.sh).
3. The t-reuse gradient check and the NFE bench, ~1 h of card, once the draw ends.
4. The two 500-x1 smokes.
5. The full run with the winner.
6. **A live critic as round 2's reward**, if round 1 moves the held-out judges (owner, 2026-11-07). The live critics
   never failed by being gamed for long: each tell was learned within a few hundred steps and the replay buffer closed
   the rest. What failed was the generator step, a surrogate gradient (todo/180). EAM replaces exactly that step, so a
   critic trained on EAM's own x1 buffer (128 fakes a step, free) is a fair reward. Three changes come with it:
   * **The leash re-anchors.** A critic of data against the *current* model estimates log p_data / p_current, and
     tilting the frozen teacher by that ratio has the wrong fixed point (at parity r = 0 and the target falls back
     to the teacher). So v_base is a lagging copy of the LoRA (EMA, or rebased each round), which is a GAN whose
     generator step is an exact regression.
   * **The reward is the critic's calibrated logit on raw x1.** The finish (Potts, chroma) is not differentiable, and
     the live critics read it (todo/185's finish tell). A saturated critic (0.96) gives logits whose gradient
     vanishes or blows up, so coeff_r's clamp and the logit, not the sigmoid.
   * **The judges move again.** Once a pixel critic is in the reward it is not a judge. A fresh convnext critic and
     DINOv2-B are, with R@1 within its CI, since a fixed leash no longer holds the prompt.
