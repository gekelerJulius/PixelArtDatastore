# Frozen-critic run: 2.5 h of full-strength pull against critics that never move (`scratchpad/frozen.sh`)

previous: [Where the critics catch the h39 draws (probes/critic_tells.py, critic_words.py; CPU, 128 draws vs 128
held-out reals)](03-where-the-critics-catch-the-h39-draws-probes-criti.md) · part 4 of [180. DUO: the scene LoRA against
two live critics, trained while its hourly benches improve](../180-duo-two-live-critics.md)

Branch from adv2 h48.0 (`iris_scene_k2_frozen`), `duo_acc = [0.6, 0.0]` and `sig_cr = 0` so no critic takes a step (log:
every
`n_*` 0), gate 1 for every pull term, 12,332 -> 12,766 = 217 G steps / 2.5 h. The question left open since hour 12: with
the moving target removed, does the pull lower a fixed critic's loss on fresh draws?

Same 24 prompts x 4 seeds, scored by the one frozen critic (`crit_50.5h.pt`), mean logit (within-prompt SD / between):
| draws | sig | pix | full |
|---|---|---|---|
| adv2 h48.0 (before) | +0.059 | -0.767 | -2.007 |
| frozen run h50.5 (after) | +0.154 | -0.645 | -2.353 |
| change | +0.095 | +0.12 | **-0.35** |
Between-prompt SD is 0.27 / 0.93 / 1.68, so on 24 prompts a mean's SE is ~0.06 / 0.19 / 0.34: **none of the three
moved**
beyond noise. Training-time `g_*` (softplus(-logit) on the step's own fake) did not fall either (sig 0.81 -> 0.67,
pix 1.15 -> 1.2-1.8, full 1.1 -> 2.0-4.4, noisy). The critics' verdict on a draw is strongly "fake" (full -2.0..-2.4),
so
this is not a critic at 0.5 with nothing to give.
Best-of-M on the frozen critic, same draws: cross-critic gains +0.32..+0.61 (pick by pix -> sig +0.51, full +0.61; pick
by
full -> sig +0.54, pix +0.40), a little higher than adv2's +0.15..+0.62, same ballpark.

Reading: a fixed critic that clearly says "fake" is not lowered by the pull in 217 G steps. That rules out "the critic
keeps
moving" as the reason the generator does not catch up. What it does NOT separate: a gradient that points the wrong way
(sig 0.8-1.5% faithful at L2 8, pix/full 50-90% but through the snap and finish) from a dose too small to see
(217 G steps; the whole history is ~6,000). Next: a direct dose test that does not need the whole run - take ONE
fixed batch of fakes, step the LoRA only on the pull for N steps, and read the critic on the SAME prompts and seeds.

## 5x LR dose test diverged; weight-space line search (`probes/pull_linesearch.py`)

**Dose test (train.lr 5e-4, critics frozen, from adv2 h48.0): stopped after ~85 steps.** Flow loss went 0.07 -> 0.2-1.2
within
50 steps and the critics' pull losses rose, not fell (g_sig 0.45 -> 1.0-1.6, g_full 0.03 -> 5-12). A 5x step is not a
5x dose of the pull, it is damage. (`train.lr` is now a knob; Adam's state carries its own rate, so it is set after the
load.)

**Line search along the pull's own LoRA gradient, same draw re-drawn at the same seed.** One rollout with grad per
prompt,
the gradient of softplus(-logit) of sig / pix / full, a step of fixed L2 in LoRA space (Adam at 1e-4 moves ~1.0), the
draw
repeated and ALL three critics read. Mean logit change vs the unstepped draw, 5 prompts (the 6th, a big scene, OOMed),
random-direction control +-0.1..0.3:
| direction | size | d sig | d pix | d full |
|---|---|---|---|---|
| random | 0.3 / 1 / 3 | -0.01..-0.04 | +0.1..+0.2 | +0.06..+0.10 |
| sig | 0.3 | **+0.14** | -0.53 | -0.96 |
| sig | 1.0 | +0.03 | -1.83 | -6.95 |
| sig | 3.0 | -0.09 | -3.95 | -7.94 |
| pix | 0.3 | -0.11 | **+0.67** | -0.11 |
| pix | 1.0 | -0.61 | +0.71 | -5.18 |
| full | 0.3 | -0.07 | +0.60 | **+0.41** |
| full | 1.0 | -0.34 | +1.26 | **-3.18** |
| full | 3.0 | -0.39 | +0.06 | **-4.97** |

Three readings. (1) Each gradient is faithful to its own critic only at a step of ~0.3 (sig +0.14, pix +0.67, full
+0.41);
at ~1.0, the size Adam takes, even full's own direction LOWERS full by 3.2. The loss surface through the sampler, the
snap
and the finish is non-linear past that. (2) The pulls fight: the sig step lowers pix and full (to -7), the pix step
lowers
sig and full. Summed, as `weigh` does, they cancel on the shared directions and what is left is the part each critic
alone owns, which a 217-step run could not move (frozen-critic entry above). (3) The single-draw gain is overfit to that
seed;
this does not yet say it carries to another prompt. Next: step on draw A, read draws B (other prompts), and a trainer
run at
a step near 0.3 (lr 3e-5) to see whether a faithful step size accumulates.

### Discrete palette-flip step (probes/discrete_step.py, 24 draws of cr415, frozen crit_50.5h, CPU fp32, 2026-11-05)

Why: snap_efficacy found a continuous step worth +2.3 (pix) with no snap and +0.2 through it, because the snap is an
argmin. Here the
step is the flips themselves: best palette colour per pixel by g.(c - x), top FRAC of pixels, critic reads the result.

| critic | frac | realised (grad) | random flips | predicted |
|---|---|---|---|---|
| full | 0.5% | +1.03 +- 0.22 (83% improve) | -0.12 | +20 |
| full | 2% | +2.20 +- 0.33 | +0.68 | +50 |
| full | 5% | +2.86 +- 0.37 (96%) | +1.31 | +85 |
| pix | 5% | -0.32 +- 0.26 | -0.85 | +35 |
| sig | 5% | -0.05 +- 0.03 | -0.28 | +23 |

* Only full has a gradient that survives discretisation (realised 3-5% of linear, still positive). pix and sig do no
  better than
  random. Supports the one-critic arm (scratchpad/fullonly.sh).
* An 8-round verified search (re-gradient, keep a flip set only if the real logit rose) lifts full by **+7.7 +- 0.6**.
  Whether that
  is a real improvement or an exploit is the next read: the same images scored by pix and sig (discrete_step2.log) and
  looked at
  (scratchpad/discrete_search.npz).
* Design if it holds: the critic as a local-search teacher - flow loss toward the verified-improved palette image, no
  gradient
  through sampler or snap, no norm matching.

Cross-critic read of the verified search (12 draws, discrete_step2.log): full +7.1 +- 0.9, pix -0.38 +- 0.45, sig -0.27
+- 0.05, and the
images (scratchpad/discrete_search.png) are the draw drowned in salt-and-pepper speckle over 12-24% of pixels. **The
full critic rewards
noise**, which it never saw as a fake; so its gradient points at speckle that the finish then removes, which is one root
cause of a pull
that does not move the generator. Fix on the critic side: `train.full_adv` (the critic trains on its own greedy
palette-flip fake, a
hard negative in the neighbourhood the generator moves in). fullonly.sh now runs it at 0.03. Check on the finished arm:
re-run
discrete_step.py on its critic; the search gain should fall and sig/pix should stop reading the result lower.

### lr3 and the backbone bench (2026-11-05)

* **lr 3e-5 against the frozen critic, 50.5h** (mean logit of the draw): sig +0.095, pix -0.631, full -1.775, against
  adv2 before
  (+0.059 / -0.767 / -2.007) and frozen at lr 1e-4 (+0.154 / -0.645 / -2.353). Within-prompt SDs 0.13 / 0.70 / 1.38, so
  the three
  arms are inside each other's noise: a lower LR does not make the pull accumulate.
* **Critic backbone** (`probes/pixel_critic_init.py`, 128 px native crops at 2x NEAREST, 300 steps, one fold, CPU),
  held-out AUC:

  | backbone | FREEZE=0 | FREEZE=0.5 |
  |---|---|---|
  | convnext_tiny | 0.840 | 0.827 |
  | resnet50 | 0.827 | 0.807 |
  | efficientnet_b2 | 0.771 | 0.750 |
  | resnet18 | 0.564 (unstable) | 0.794 |

  convnext_tiny is the stable best; resnet18 only trains with half of it frozen.
* **One-critic arm** (`scratchpad/fullonly.sh`): adv2 h48.0, w_pix = w_sig = w_col = 0, `full_adv = 0.03`, 3 h. The
  first launch died
  loading adv2's disc (the dropped `col` head's keys); `Critics.load_state_dict` now skips heads the recipe does not
  build.
  **Result at 51.0h (3 h):** DINO C2ST 0.916 [0.881, 0.948] (adv2 h47.5: 0.915), SigLIP 0.815 (0.813), prompt R@1 0.445
  (0.398; noise band 0.469-0.492).
  Indistinguishability did not move; prompt following improved a little. Removing the three pulls neither helped nor
  hurt in 3 h,
  so the pulls were not what held the score. It trains on to 56 h.
  Held-out AUC of its critics at 51.0h (reals held out vs draws): sig 0.913, pix 0.965, full 0.960 (the only critic
  still pulling; train>held 0.44-0.45,
  so no memorising). The full critic judges well and 3 h of pulling from it alone did not move the draws: the critic is
  not the limit, the path from its
  gradient to the weights is. Next: discrete_step.py on this critic, then the verified-search teacher (flow loss toward
  the searched image).
* **Discrete step on the one-critic arm's critic (51.0h):** verified search on `full` gains +0.022 (adv2: +7.7), so
  `full_adv` made it robust to palette flips.
  But the first-order gain is no guide at all: predicted +17..+70 for a flip step, realised -0.7..-2.9, no better than
  random flips (-0.9..-3.7). pix still
  reads the grad flips +2..+4.8 (random +0.1..+2.5), sig +0.00..+0.09. No verified-search teacher then (nothing to
  find), and the critic's slope
  where the draws are is not a usable direction. R1 (0.1) flattens it at reals only; arm `scratchpad/fullonly_r2.sh`
  adds R2 at the fakes (`r2_pix = 0.3`). It was never started: the root-cause analysis below retires critic-side
  regularisers as a route.

## Root cause of the stall (analysis of h11-h56, 2026-11-06)

**What holds.** The critics are good judges: held-out AUC 0.91-0.97, train vs held-out reals ~0.5, so no memorising.
They also
read texture and pixel structure rather than meaning (pooled SigLIP probe 0.533). The run improved on base Iris up to
about h27
(DINO 0.95 -> 0.89) and has sat in DINO 0.88-0.92 since, through about 15 arms.

**What fails is the step from a critic's verdict to a weight change, and it fails structurally.** The gradient the LoRA
receives
is not the gradient of the critic on the deploy image. It is a surrogate built from four approximations, each chosen for
memory,
and each overstates what a step will do:
1. **Snap and finish are straight-through.** Only 4-14% of the image-space gain survives (snap_efficacy), and the
   relaxed snap
   is no better.
2. **The trajectory is cut.** `rollout.fn` detaches z at every call, so the gradient assumes that the ~23 later
   denoising
   calls do not react to a change made at a kept call. They do: later steps pull z back toward what the model already
   draws.
3. **Guidance is cut.** Only the caption branch carries gradient, weighted by style_cfg 6, while the null and style-less
   branches, which share the same LoRA, are no_grad. Deploy mixes them as -2u - 3n + 6c, so any change the LoRA makes to
   all
   three branches alike (palette, flatness, texture: exactly the tells) lands at 1x and the surrogate counts it at 6x.
4. **Only 2 of 25 calls** carry gradient, and there is one draw per step.

The measurements fit this: the line search's own-direction gain is positive at LoRA step 0.3 and negative at Adam's 1.0.
A
frozen critic is not lowered in 217 steps. 30x weight, 5x LR and 1/3 LR all fail. Removing three pulls changes nothing.
The raw
weights are far worse than their EMA (SigLIP 0.96 vs 0.63), because each step is mostly noise that the average removes.
Every
fix so far (R1, sig_cr noise / adv, aug_flip / shift, full_adv, relaxed snap, one critic, and R2, which was queued and
never started) acts on the critic's
slope. None of them can repair items 1-4, which sit between the critic and the weights.

Two smaller mismatches compound it. The critics train on the raw weights' rollouts, which are much worse than the EMA
that
deploys. And best-of-M shows the critics rank seeds mostly independently (+0.15..+0.62 SD across critics), so the summed
pulls
cancel on shared directions (line search: the sig step lowers full by 7).

**Fix: stop differentiating the sampler; learn from the critics' verdicts on finished deploy draws.**
* **A (first). Online preference tuning (Diffusion-DPO).** Per prompt, draw M finished deploy images with no grad. The
  critics
  rank them (sum of standardised logits). The DPO loss is the flow loss's winner-minus-loser margin against a frozen
  reference
  LoRA, at random t. No gradient passes through the sampler, the snap or the guidance. Ranking within a prompt removes
  between-prompt variance (full: 1.68 between against 0.92 within). The targets are finished discrete images, so the
  model
  learns to draw the snap's output instead of relying on it. Per step, the cost is draws plus four flow forwards, with
  no
  rollout graph. The critics keep training on the same draws, so the reward cannot go stale. Yardstick: held-out critic
  AUC
  and DINO C2ST against 56h, plus R@1 and variety.
* **B (cheap gate, alongside). Guidance as a tell.** Live-critic held-out AUC on the same LoRA drawn at c3s6, c2s3 and
  c1.5s1.5.
  If AUC falls steeply as guidance drops, much of the tell is the sampler. Then the reference and the DPO draws should
  use the
  lower guidance, or guidance should be distilled.
* **C (endgame if A stalls).** Generate pixel art natively: a palette plus a per-pixel index map, with a categorical
  loss. Then
  palette, grid and flat regions come from the model rather than from a projection.
* Retire: further critic-side regularisers as a route to the pull.

**A, built (6e32fbe) and not run.** The owner notes that best-image preference tuning has already failed here, so the
route moved to discriminator guidance (todo/185). `train.dpo = M` draws M deploy images per G step (no grad,
`palette="fit"` as deploy, not the
palette head's lloyd palette that the pull's rollouts used, a third train/deploy mismatch), and sig/pix/full each
z-score
them within the group. The summed z picks the winner and the loser. `dpo.backward` adds Wallace et al.'s loss on the
step's
t and noise against `dpo_ref` (the 56h EMA, which is also the policy's start, raw = EMA). The flow loss stays. The pulls
are
off. The critics still train on fakes[0]. Run: `scratchpad/iris_scene_k2_dpo`, M=4, beta=1000, from fullonly 56h.
Live yardstick: `d_sig`/`d_pix`/`d_full` (mean critic logit of the group) rising while the critics keep training.
