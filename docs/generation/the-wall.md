# The wall: the critics know, their gradients do not (2026-11-09)

The papers this cites are in [papers/README.md](../../papers/README.md). What each one claims, what of it
carries over to us, and what happened when we tried it are in [papers/ledger.md](../../papers/ledger.md).

## The wall in one paragraph

Our critics can tell our draws from the reals. Held-out, the live DUO critics read AUC 0.91-0.97 (todo/180), and
a frozen linear head on SigLIP ranks draws well enough that best-of-16 by it buys R@1 +0.172, SigLIP -0.045 and
KID -0.043 against a null that moves nothing (todo/189). **That knowledge has never reached the generator through a
critic's input gradient.** The input gradient of a classifier that discriminates pixel art does not point towards
the data. 86% of its energy is finer than 4x4 blocks. A 2/255 step along it buys +10.8 of logit raw, and only +1.3
once the step is re-finished. If the pull is averaged so that it stops being noise, its consistent direction is a
global colour and stripe shift (todo/189 v3: pink cast, banding, speckle). Every route built on that gradient has
ended the same way: DDO self-play, ADT, DUO on Iris after hour 18, EAM on the head, DG, and the soft-snap DUO arms
v1, v1b, v1c, v2 and v3. Each was either flat or gamed. The snap and the finish make this worse, because they erase
the half of the gradient that is visible. But they are not the cause: v1's soft snap removed them, and the
generator gamed the critic through the colours instead.

**So the wall is the carrier, not the critic.** Anything that hands a discriminator's knowledge to the weights by
differentiating the discriminator with respect to pixels will hit it again, whatever the model (Iris, Turbo, the
student), the critic (CNN, ResNet-18 with R1, SigLIP head) or the snap (hard, straight-through, soft).

## Why it is a wall and not a tuning problem

| fact | where measured | what it rules out |
|---|---|---|
| critic gradients are high-frequency; re-finishing keeps 4-14% of the gain | todo/180, todo/189 `head_adversarial.py` | a better step size, a low-pass, EOT over rolls (each tried) |
| the averaged gradient is a global colour/stripe drift | todo/189 v3 | "more samples per step" (the noise was the only useful part) |
| a refit CNN closes its last exploit, but each next edit is worse by eye | todo/189 pixel-only rounds, 32 px CNN and ResNet-18 + R1 | "keep the critic live and it will stay honest" |
| a frozen head stays exploitable at +2.1-2.4 gaps, every round | todo/189 joint rounds | using the head's gradient at all |
| Iris DUO improved for 18 h and then stalled | todo/180 | "train longer" |
| the denoiser already knows the data: the LoRA's x0 reaches its real's edge share as t -> 0 on real inputs | todo/167 | "the model lacks the knowledge" |
| selection by the same critics works | todo/189 best-of-16 | "the critics are wrong" |

Two of those rows matter most. The knowledge is present twice: in the critics, and in the denoiser's own score on
real inputs. The gap sits in **how either reaches the sampler's output**.

Why Iris DUO still improved for 18 h fits this picture. Early on, the gap between draws and reals is coarse:
saturation, missing detail, layout. At those scales a critic's gradient and the data direction mostly agree. Once
the coarse gaps closed, what was left to discriminate was fine texture, and there the gradient is adversarial. The
stall is the point where the coarse share of the gradient runs out.

## The parts with no solution yet

Each part is listed with its status. P1 to P3 are mechanical, P4 is the wall itself, and P5 to P8 are what any fix
also has to survive.

* **P1. The snap and the finish are not differentiable.** Straight-through keeps 4-14% of the gain. A soft snap
  (Gumbel or temperature softmax over the palette) makes the path exact, and that only exposes P4. *Open:* nothing
  tried makes the deployed, snapped image the thing the loss is computed on.
* **P2. Sampler gradient fidelity.** On Iris, 2 of 25 calls carried gradient. Guidance enters as -2u - 3n + 6c,
  and only c carried gradient. *Turbo removes most of this*: it uses 4 calls, has no CFG, and its trajectory is
  deterministic. Measured (todo/190): through all 4 calls fits at 768² (8.1 GB, 6.8 s) and not at 1024², where 2 of 4
  fit (7.6 GB, 7.9 s).
* **P3. Turbo draws only near 1024².** At deploy's K 2 canvases (256-384 px) it draws noise. At K ~6
  (`K_SIDE=1024`) it is clean. A 1024² canvas costs 4.6 s an image (592 s for 128), and it is also the memory
  ceiling for P2. SDXL-Lightning (2402.13929) reports that a distill trained on squares degrades off-shape at 1-2
  steps and that distilling on several aspect ratios fixes it, which is a short multi-size fine-tune if we need
  smaller canvases.
* **P4. The critic's input gradient is not a direction towards the data (the wall).** See above.
* **P5. The bench cannot certify small gains.** scene128 is n = 128 per arm, and the SigLIP probe saturates for
  far-off arms (student-recipe-review.md, "the trunk never stalled"). Held-out live-critic AUC, KID and DINO C2ST
  are the instruments that keep resolving, and the eye is the final judge.
* **P6. Train/deploy mismatch.** Critics train on raw rollouts, the EMA deploys, and raw weights bench much worse
  (SigLIP 0.96 against the EMA's 0.63, todo/180). RAFT showed that training on *finished* draws feeds the finish's
  artefacts back (-0.11 pixel_ens, todo/189).
* **P7. Variety.** Reverse-KL and mode-seeking objectives (DMD, adversarial) lose recall. dmd1 lost recall 0.152
  -> 0.099 and R@1 0.414 -> 0.336 in an hour (student-recipe-review.md). Turbo's own published numbers trade
  LongText and OneIG for speed (Iris-3B card).
* **P8. Memory.** A 3B model plus two or three LoRA copies (generator, fake score, surrogate reward) plus backprop
  must fit at 1024² on 12 GB. In int8, Iris resident was 6.19 GB. Turbo ships bf16 at 5.98 GB.

## Turbo, measured so far (2026-11-09)

scene128. Differences are AUC against Iris DUO h18 (`s128_duo_18h_twin3`): positive is easier to tell from the
reals. Paired bootstrap 95%.

| arm | pixel_ens | siglip | kid | named | R@1 | cos | s / image |
|---|---|---|---|---|---|---|---|
| Turbo, no LoRA, K_SIDE 1024, sigmas 1/.938/.833/.625 | +0.232 [+0.164, +0.302] | +0.303 [+0.237, +0.369] | +0.033 | +0.221 | +0.047 [-0.023, +0.117] | +0.004 | 4.6 |
| Turbo + h18 LoRA, same | +0.286 [+0.225, +0.350] | +0.284 [+0.224, +0.346] | +0.029 | +0.203 | +0.000 [-0.062, +0.062] | +0.001 | 5.0 |
| plain Iris, no LoRA, deploy's K 2, 25 steps, CFG 3 / style 6 | +0.234 [+0.156, +0.317] | +0.365 [+0.297, +0.438] | +0.286 | +0.227 | -0.414 [-0.516, -0.320] | -0.061 | 16.9 |

Plain Turbo against plain Iris, both without a LoRA: pixel_ens -0.002 [-0.050, +0.044], SigLIP -0.063 [-0.100, -0.024],
KID -0.252, R@1 +0.461 [+0.367, +0.555], at 3.7x the speed (592 s against 2,162 s for 128). This comparison flatters
Turbo: at deploy's K 2 plain Iris shreds a third of the canvases into noise as Turbo does (both base models are
1024²-native, and only the scene LoRA taught Iris small canvases), which is most of its R@1 and KID loss. Iris at
`K_SIDE=1024` would be the fair arm, at ~3 h for 128 (75 calls an image). It was not run, because no decision
hangs on it: Turbo is already at h18's R@1 and is the base the options below need.

Plain Turbo follows prompts as well as h18, and by eye it is crisp, detailed and clean, often more complete than
h18 (`scratchpad/iris_palsample/s128_turbo0`). Both critics still tell it apart far more easily, because it draws
an illustrated stock pixel-art look (outlines, frames, rich shading) and not the corpus's. **The h18 LoRA does
not transfer**: on Turbo it washes the colours out and adds noisy shading, and it benches level with plain Turbo.
It was trained against the 25-step guided trajectory, and Turbo's 4-step unguided one is a different function of
the same weights. Turbo needs its own domain adaptation, which is O1 or O2 below and not a reused LoRA.

## The options that change the carrier, best first

Each option says how it changes the carrier, the measurement that kills it on a sample before any run is booked,
and what it does not fix. "Data-ward test" means: take finished draws, apply the option's update direction at a
fixed small norm, re-finish, then score with an *independent* critic that never saw the step, and look at the
images. This is the probe that failed every critic-gradient route (`probes/head_adversarial.py`,
`probes/critic_joint_rounds.py`), so any new route can be checked the same way in minutes.

### O1. A score difference instead of a classifier gradient (DMD/TDM on Turbo, real score from our data)

DMD (2311.18828, 2405.14867) and TDM (2503.06674, Turbo's own distillation) move the generator along
s_fake(x_t) - s_real(x_t). That is the gradient of a KL between two densities, both estimated by denoisers on
*noised* samples. It points towards the data by construction, as far as the real score knows the data, and todo/167
measured that our LoRA's score does. The noise also removes the channel where P4 lives. At t of 0.3 or more,
texture finer than 4x4 is under the noise, so the update acts at the scales that survive the snap.

Why this is not dmd1 again: dmd1 ran on the 97M student, used a CFG 3 real score (1.4-1.5x the reals' chroma, so
it handed over Iris's saturation), and could make 4,300 samples an hour. Here:
* the generator is Turbo, already a TDM generator, so it sits at the method's fixed point;
* the real score is the unguided data-trained LoRA, or DDO's at low CFG;
* the samples are 4 calls each.

*Gate:* the data-ward test with the update set to (fake x0 - real x0) at t in {0.3, 0.5, 0.7}. The fake score is a
LoRA copy fitted for ~500 steps on Turbo's draws. The gate passes if the independent critic gains, the gain
survives the finish, and by eye the result is cleaner, not speckled. *Does not fix:* P7 (mode-seeking, so pair it
with a recall check), or P8 (three LoRAs; measure first).

### O2. Critics as labels, never as gradients (TDM-R1's surrogate reward)

TDM-R1 (2603.07700) is built for this case. It takes a TDM few-step generator and a reward that cannot be
differentiated. It learns a *diffusion-parameterised* surrogate reward from groups ranked by the true reward: the
reward is a log-ratio of a LoRA'd denoiser against a reference, at each step of the deterministic 4-step path. The
generator is then trained on that surrogate plus TDM's distribution-level KL to the teacher. LaSRO (2411.15247)
reaches the same design for 2-step SDXL: the surrogate reward sits in the latent space, on a pretrained diffusion
backbone. It reports that policy-gradient and Diffusion-DPO methods blur few-step models, which is also our
owner's experience with DPO-style tuning.

For us the reward is the held-out critics' score, plus palette exactness and colour count ≤ the reals', all
computed **after the snap and the finish**. Since that reward is never differentiated, P1 disappears: the
deployed image is the one being judged. The gradient that reaches the weights is a denoiser's, as in O1, so the
carrier changes too. This is also the only route that compounds what best-of-16 already shows works.

*Gate:* fit the surrogate on one round of Turbo draws (8 per prompt, ranked by the held-out critics). Then check
(a) that its rank agreement with the critics on held-out draws beats a shuffled-label control, and (b) that the
data-ward test holds along its gradient. *Does not fix:* reward shape, since a critic that rewards dither
everywhere is copied faithfully. Keep the critics refitted and add the colour and palette terms.

### O3. A critic that reads the noised latent (LADD / APT / Flash-DMD shape)

LADD (2403.12015), APT (2501.08316) and Flash-DMD (2511.20549) discriminate the generator's own diffusion features
at a noise level t, not clean pixels. Two things follow:
* the noise suppresses the high-frequency adversarial channel (P4);
* the backbone's features already encode the prompt, which a pooled caption-agnostic head did not (DG failed on
  that, todo/185).

APT needed an approximated R1 to avoid collapse at 3B, and Flash-DMD applies the adversarial term only at the
low-noise step, letting DM loss carry the high-noise ones. *Gate:* run the data-ward test on a critic over
Turbo-block features at t = 0.5. Read the gradient energy share above 4x4 against `head_adversarial.py`'s 14%, and
the re-finished gain against its +1.3. *Does not fix:* P1, unless it is combined with O2.

### O4. An output space where the snap is the model (palette + index map)

SD-πXL (2410.06236) optimises an H x W x n palette-logit image with Gumbel-softmax. REDGE (2601.00781) and the
rotation trick (2410.06424) are better estimators through a categorical or VQ step than straight-through. A head on
Turbo's last features that emits palette logits plus an index map would make P1 exact. The owner's reading holds:
it is acceptable only as a head that keeps Iris's semantics. **v1 already showed that fixing P1 alone exposes P4**,
so this is necessary at most, never sufficient. It belongs under O1 or O2, not instead of them.

### O5. Deploy-time selection (works today)

Best-of-n by the held-out critics is the one lever measured to move the bench without being gamed. On Turbo, n = 16
is ~74 s an image, which is within the 10-minute cap and over the 1-minute ideal (memory: generation time budget).
It also makes O2's training data, because each round of best-of-n is a ranked group.

### What not to retry, and why

* **Any classifier's input gradient, however it is smoothed or averaged.** That covers DUO's pull, EAM on a frozen
  head, DG with a clean-image head, and soft-snap DUO. The averaged direction is a drift (v3), and the noise was the
  only useful part (v1c).
* **SFT on our own finished picks (RAFT).** It costs more pixel than the pick buys, because the finish's artefacts
  become targets (todo/189). Picks are labels for O2, not targets.
* **Diffusion-DPO and other denoising-loss RL on a few-step model.** TDM-R1 § 3.2 and LaSRO report that it blurs,
  and it matches the owner's DPO experience.
* **DMD with a CFG 3 real score.** It hands over the teacher's saturation (dmd1).

## Order

1. Finish the Turbo bench: the h18 LoRA's transfer, and wall time.
2. Measure memory and time for one full-backprop step on Turbo at ~1024², with 1, 2 and 3 LoRA copies (P2, P8).
3. Run the data-ward tests for O1 and O3 on Turbo's draws. Both are minutes of card, and they decide whether a
   score difference or a noised-feature critic escapes P4 where every clean-pixel critic failed.
4. Of whichever passes, run O1 or O2 as a training run, judged by held-out critic AUC, KID, DINO C2ST, recall and by
   eye on a 30-minute checkpoint clock.
5. Run O5 at deploy throughout.

**Where this stands (2026-11-09):** the step-and-refinish test is blind even to the true data direction. The
alignment test (`probes/dataward_cos.py`) settles it. The critics' input gradient aligns with real - rendition at
0.000 +-0.001 in every scale band. O1's score difference aligns at +0.091 [+0.071, +0.113] at t 0.7 once its >32 px
band is dropped. Gate records, the planned run, and the ranked fallbacks if it fails, are in
todo/190 § "Expected outcomes and fallbacks". The fallbacks add one option not listed above: generating on the
native cell grid, so sub-cell detail cannot exist.
