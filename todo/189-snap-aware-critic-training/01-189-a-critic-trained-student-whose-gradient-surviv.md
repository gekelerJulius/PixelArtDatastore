# 189. A critic-trained student whose gradient survives the snap: what it needs, and the options

part 1 of [189. A critic-trained student whose gradient survives the snap: what it needs, and the
options](../189-snap-aware-critic-training.md) · next: [The recipe the probes converge on
(2026-11-08)](02-the-recipe-the-probes-converge-on-2026-11-08.md)

* **Status quo** - sduo4 h2 (8 steps + deploy finish) reads pixel_ens 0.620, SigLIP 0.98 (scene128 C2ST), KID 0.116.
  Every gradient route from a critic or reward to the generator has stalled or gamed: DDO self-play (saturates), ADT
  (critic never learned), DUO on Iris (critics frozen above 0.8, generator never caught them), EAM on the student and
  on Iris (todo/186: the head's gradient is adversarial). The gradient-free route works: best-of-16 by the frozen head's
  r gives SigLIP -0.045, KID -0.043, R@1 +0.172 against a null that moves nothing (below). RAFT round 1 is running.
* **Improvement** - one run that combines a live critic, a reward gradient taken through the snap, and the head's picks
  as data. Yardstick: the bench, finished and raw, each against its own baseline (sduo4_h2g, sduo4_h2_raw), plus the
  attack probe on every critic checkpoint: its gradient's gain must not beat what the bench sees.
* **Code ready** - partial. The probes exist (`probes/head_adversarial.py`, `probes/head_palette_attack.py`). The SYN
  path in `probes/student.py` takes the picks, and `probes/student_eam.py` does EAM on the student. The soft-palette
  snap in the rollout, and the critic changes listed below, are not written.
* **Time** - RAFT rounds: ~2.5 h of card each (8 seeds x 3,000 rows, then 1 h of training, then a 1 h control). The
  combined run: a day of code, then hours of card on a 30-min checkpoint clock.

## What the snap does to a gradient (2026-11-08)

Every draw is snapped twice. The sampler projects x0 onto the grid and, from t_fit, onto the palette (`gen/solver.py`).
Then the finish runs on the uint8 draw: Potts relabel, chroma, twins (`gen/finish.py`, `student_swap.finish`). In
training, the projection is straight-through: the value is the snapped x0, and the gradient goes to the unsnapped one
as if the snap were the identity. DUO's `rollout_deploy` scored `ps.finish` the same way.

So any critic or reward gradient read off a snapped image reaches the generator as a request for a *continuous* move.
Any part of that move smaller than one palette step is erased by the next snap. The generator can learn it, and it
shows up nowhere.

**`probes/head_adversarial.py`** (8 finished sduo4_h2g draws, mean r -7.36): 86% of grad r's energy is finer than
4x4 blocks. A step at RMS 2/255 raises r by **+10.8**, which is the whole student-to-reals gap. Re-finished, the gain
is +1.3. At 8/255 it is +12.8 raw and +5.9 finished. A 4x4 low-pass and an EOT mean over pixel rolls do not fix it.
The head is fooled by noise that cannot be seen. The finish is what *removes* the gain, not what lets it through.

## The palette-space probe: the snap is not the head's only blind spot

**`probes/head_palette_attack.py`**: every pixel is a softmax (tau 0.5) over the finished draw's own colours. Adam
ascends r through that soft image, and the result is read back hard (argmax). Every change is then a whole colour
swap that the snap keeps. A control swaps the same number of pixels to random colours of the same palette. The run
was stopped after 3 of its 8 draws because the result was not close:

| draw (colours) | r0 | pixels swapped (10 steps) | hard | hard + finish | same count of random swaps |
|---|---|---|---|---|---|
| 1 (10) | -2.2 | 0.51 | +34.7 | +32.3 | -8.6 |
| 2 (107) | -7.7 | 0.68 | +55.0 | +52.7 | -13.9 |
| 3 (6) | -9.1 | 0.44 | +58.4 | +56.8 | -11.4 |

30 steps add 2-9 more. By eye (`scratchpad/head_palette_attack_{i}_{n}.npy`), the drawings dissolve into speckle of
their own colours. The silhouette survives, but every flat fill becomes noise.

What it shows:
* **The gain survives the snap.** Hard and re-finished r are within 2-3 of the soft one. A colour-swap-only gradient
  passes the quantiser, as intended.
* **And it is still adversarial.** r rises about 5x the student-to-reals gap, on images that are plainly worse. The
  head is not fooled because a move is invisible, but because it is unconstrained: half the pixels can change.
* **The head is not just noise-loving.** Random swaps of the same count *lower* r by 5-7. The gradient finds a specific
  speckle pattern that the frozen SigLIP/DINO features read as real.
* **Ranking still works.** Picking among the generator's own draws never offers the head speckle, which is why
  best-of-n transfers to the bench (below). The head is a good judge of draws and a bad target for a gradient.

So a soft-palette snap is **necessary but not sufficient**. It stops the invisible half of the exploit. The visible
half needs a critic that learns the exploit as a fake tell, or a step the critic's blind spots cannot fit into.
The full 8-draw rerun: **+65.5 r** hard + finish after 10 steps (+70.5 after 30), random swaps -4.0.

**Constrained steps (A3, A4), same 8 draws, 2026-11-08** (`REGION=1`; the budget readout is in every run):

| step | pixels changed | hard + finish | random swaps, same count |
|---|---|---|---|
| per pixel (above) | 0.60 | +65.5 | -4.0 |
| per same-colour region (A3) | 0.64 | **+34.5** | -2.8 |
| per pixel, top 1% by logit margin (A4) | 0.01 | +1.9 | |
| per pixel, top 2% | 0.02 | +2.7 | |
| per region, top 1% / 2% of pixels | 0.01 / 0.02 | +1.0 / +1.6 | |

The budget rows are read hard, before the finish.

* **A3 does not fix it.** By eye (`scratchpad/head_palette_attack_region_{i}_10.npy`), the speckle is gone, and each
  draw is recoloured patch by patch into camouflage: hills in random greens and magentas, sky in blocks. It is just as
  plainly worse, and still +35 r, 3.5x the student-to-reals gap. The head's blind spot is not high frequency alone.
* **A4 caps the gain, but not usefully.** At 1-2% of pixels, r gains +1 to +3, a tenth to a third of the gap. That is
  bounded, but a generator step that is legal only at that size would need tens of independent steps to close the
  gap, and nothing says the sum of those steps stays off the camouflage path. There was no random control at the
  budget, so the +1 to +3 is an upper bound on its signal.
* So no constraint on the step makes the *frozen* head safe as a target. The remaining question is B6 / B1: whether
  a head refitted on its own exploits closes them.

**Refitting the head on its exploits (B6 with replay), 2026-11-08** (`probes/head_refit_rounds.py`). Each round
attacks 16 train-prompt draws (palette space, 10 steps), adds them to every earlier round's as fakes (x8 weight), and
refits. 8 draws from the head's val split are attacked afresh against each round's head:

| round | exploits in the fit | fresh attack on held-out | last round's held-out exploits, under this head | val fake AUC |
|---|---|---|---|---|
| 0 (frozen head) | 0 | +75.2 (min +51.9) | | 1.000 |
| 1 | 16 | +49.9 (min +40.7) | +8.2 | 1.000 |
| 2 | 32 | +50.0 (min +43.1) | +15.8 | 0.999 |
| 3 | 48 | +47.6 (min +39.1) | +11.9 | 0.998 |

* **Each refit learns the exploits it was shown, and they generalise.** Last round's attacks, on draws the head never
  saw, fall from +75 to +8 to +16. Learning them costs nothing on the genuine draws (AUC 0.998).
* **The fresh attack plateaus at about +48**, 5x the gap, from round 1 on. By eye
  (`scratchpad/head_refit_{round}_{k}.npy`)
  it is the same speckle every round, rearranged. The head learns instances, not "speckle is fake".
* So with a linear head on frozen SigLIP + DINO features, replay does not converge. The encoders pool speckle into
  features the head cannot separate from the reals without losing them. This is the "probe is blind" reading, and it
  says what the combined run's critic needs: **features that train** (B4's pixel conv critic, B5's backbone critic),
  not a refitted head on frozen ones. Next probe: the same attack on the pixel critic, and on the sum of both.

**The head and a live pixel CNN together (2026-11-08, `probes/critic_joint_rounds.py`).** The same rounds, but the
attack ascends the sum of the head and c2st.py's 32 px CNN. Each term is in units of its own reals-to-draws gap on
48 val prompts, so +1 is the whole gap. Every round, both critics are refitted on the exploits (replayed, x8):

| round | exploits in the fit | head share | pixel share | joint (min) | last round's exploits now: head / pixel |
|---|---|---|---|---|---|
| 0 | 0 | +3.10 | +0.59 | +3.69 (+2.53) | |
| 1 | 16 | +2.34 | -0.04 | +2.31 (+2.00) | -0.33 / -0.33 |
| 2 | 32 | +2.37 | -0.01 | +2.36 (+1.79) | +0.18 / -0.54 |
| 3 | 48 | +2.13 | -0.22 | +1.91 (+1.02) | +0.19 / -0.59 |

* **The pixel CNN closes its exploit after one refit, and stays closed.** A fresh attack cannot raise it from round 1
  on, and it marks earlier exploits half a gap faker than the genuine draws.
* **The head does not.** Its share sits at +2.1 to +2.4 gaps, and by eye every round is the same speckle
  (`scratchpad/critic_joint_{round}_{k}.npy`). The attacker pays the CNN a fifth of a gap to collect two from the head.
* So the head is out of every gradient. It ranks (C, best-of-n) and does nothing else. The open question for v1 is
  whether the CNN's own gradient, alone, points at visible structure: the `W_HEAD=0` rerun below.

## Why each earlier critic run stalled, read against this

| run | what stalled | snap-related? | fixed now? |
|---|---|---|---|
| DDO self-play, round 2 (past-ddo.md) | the fake term saturates: fakes are separable, d_fake -5 to -13 at any tau, so the run is MSE on reals | no, the loss shape | no. Plain DDO would stall the same way |
| ADT, 2 h on Iris | a batch-1 online DINO critic sat at 0.58-0.61 accuracy; an offline probe on the same features reads 0.964 | no, critic training | no |
| DUO on Iris, hours 9-12 | critics over DUO_ACC 0.8 skip their step and froze for thousands of G steps; their accuracy never fell; hour 12 then overfit them (speckle) | **likely.** The critics' gradient reached the LoRA straight-through the palette and finish, which is the path that erased EAM's | partly: the soft snap fixes the path, but the probe above says a frozen critic is then gamed visibly |
| EAM, student (seamf5) and Iris PoC | r up, bench worse or flat | yes, the invisible half | no; this entry |

## Best-of-n by the head transfers (2026-11-08, scratchpad/bon_head.sh)

16 seeds of sduo4 h2 on scene128, picked per prompt by r, against seed 0 (`--diff`; negative pixel/SigLIP/KID/named
is better, positive R@1/cos is better):

| arm | head r | pixel | SigLIP | KID | named | R@1 | cos |
|---|---|---|---|---|---|---|---|
| seed 1 (null) | | +0.012 [-0.029, +0.052] | -0.002 [-0.011, +0.007] | +0.006 [-0.004, +0.017] | -0.005 | +0.023 | +0.001 |
| best of 4 | -10.44 -> -7.70 | +0.000 [-0.036, +0.037] | **-0.024** [-0.039, -0.012] | **-0.027** [-0.034, -0.019] | -0.015 | **+0.117** | **+0.010** |
| best of 16 | -10.44 -> -5.36 | -0.025 [-0.066, +0.016] | **-0.045** [-0.067, -0.026] | **-0.043** [-0.051, -0.034] | **-0.029** | **+0.172** | **+0.016** |

The gain grows from 4 to 16 and shows on judges the head was not fitted on (KID, named, R@1). Pixel moves least, and
its interval at 16 still includes zero. So best-of-n alone does not close the pixel critic's gap: what the pixel
critic reads is in every seed. RAFT round 1 (`scratchpad/raft1.sh`) trains on the best of 8 for 3,000 train captions,
with an unpicked-draw control, to see whether the gain moves into the weights and compounds.

## What a combined run needs

1. **A gradient that survives the snap.** Taken through a soft palette assignment, never straight-through a hard one
   (the probe above). Hard snap at deploy, unchanged.
2. **Critics that learn the generator's exploits as fast as it finds them.** Updated on every step, so no
   accuracy-gated skip (DUO's 0.8 rule froze them), at batch >= 16 (ADT's batch 1 never learned), on finished draws
   as deploy makes them, with older fakes replayed so a beaten tell is not forgotten (past-ddo.md § critics too small).
3. **A generator loss that does not saturate.** EAM's linear reward-gradient target, or a non-saturating or hinge GAN
   loss. Not DDO's sigmoid, which goes flat exactly when the fakes are easy to spot.
4. **Critic gradients that point at visible structure.** R1 on reals, augmentation inside the medium (flips,
   right-angle turns, grid-aligned crops, integer scales), and the attack probe on every checkpoint: a gradient gain
   far above what random swaps and the bench see means the critic is gameable again.
5. **An anchor.** EAM's base-velocity term and the flow loss on reals, plus the head's picks as SYN data, so the
   generator gains from ranking even while the critics catch up.
6. **Judges it is not trained on.** The bench (pixel_ens, SigLIP, KID, named, R@1), finished and raw. Rising r or
   critic loss with a flat bench is the gaming signal, and stops the run.

## Options

**A. The gradient through the snap**
* A1. *Soft palette in the rollout*: softmax over the palette at temperature tau, annealed to hard. The probe's
  operator, in `solver.Projected.project` in place of `nearest`. Cheapest, and it keeps every pixel free, so it
  needs B to be safe.
  *Measured: A3 games the head by +35 r (camouflage); A4 caps it at +1 to +3 (above).*
* A2. *Straight-through Gumbel-softmax*: the forward pass is hard, the gradient is soft. The value the critic sees is
  exactly deploy's.
* A3. *Region-constrained steps*: average the gradient over same-colour connected regions, so the move recolours or
  reshapes regions and cannot sprinkle pixels. This attacks the speckle directly. Probe: the attack with gradient
  pooled per region, against random region swaps.
* A4. *A budget on the step*: a Potts/TV penalty on the change in assignment, or at most k% of pixels per update.
  Probe: the attack at a 1-2% budget. If r still gains the whole gap, the head is gameable even sparsely.
* A5. *Reward on a noisy state*: score x_t at mid t, as todo/185's DG did. Its gradient is low-frequency by
  construction. 185 found the caption-aware head too weak there, so it needs a head fitted at t.
* A6. *Palette indices as the output*: the generator predicts a palette and per-pixel logits. The gradient is then
  in index space by construction. A large change (memory: palette after structure), so last.

**B. Critics that keep working**
* B1. *No accuracy gate*; two time-scale learning rates (critic faster), so a winning critic still trains.
* B2. *Batch >= 16 and a replay buffer* of the last N hours' fakes.
* B3. *R1 penalty and in-medium augmentation* (DiffAugment restricted to flips, turns, grid-aligned crops).
* B4. *Heads on frozen SigLIP/DINO features, plus a small pixel-space conv critic* for grid and palette tells, which
  frozen encoders read badly. These are DUO's two critics, with B1-B3 applied.
* B5. *A critic on the student's own backbone at noisy states*, text-conditioned. FAIL (arXiv 2602.12155) found this
  the strongest. Iris's own tokens read 0.885-0.931 (past-ddo.md § (d)'s gate), below DINO's 0.964, but on Iris, not
  on the student.
* B6. *Refit the frozen head every round* on the newest draws (cheap: a linear head), as a slow live critic for
  EAM. Its gradient is still the frozen encoders', so it needs A3/A4 as well.

**C. Gradient-free, compounding** (running): RAFT rounds on the head's picks. Refit the head on each round's draws,
so the next round ranks against the new generator.

**RAFT round 1 (2026-11-09): both arms worse than h2, so SYN leaves v1.** 1 h at LR 3e-5, `SYN_P=0.5` at every t.
AUC differences on scene128 (positive is easier to tell from the reals), paired bootstrap 95%:

| arm vs base | pixel_ens | siglip | kid | R@1 |
|---|---|---|---|---|
| pick, finished vs h2 | +0.104 [+0.025, +0.181] | +0.017 [+0.007, +0.031] | +0.041 [+0.029, +0.056] | +0.109 [+0.016, +0.203] |
| s0, finished vs h2 | +0.117 [+0.034, +0.199] | +0.017 [+0.007, +0.029] | +0.081 [+0.061, +0.108] | +0.047 [-0.047, +0.141] |
| pick, raw vs h2 raw | +0.020 [-0.042, +0.082] | +0.003 [-0.000, +0.007] | -0.007 [-0.020, +0.008] | +0.070 [-0.023, +0.164] |
| s0, raw vs h2 raw | +0.057 [-0.004, +0.121] | +0.003 [+0.001, +0.007] | +0.037 [+0.021, +0.067] | +0.016 [-0.070, +0.109] |
| pick vs s0, finished | -0.013 [-0.058, +0.034] | +0.000 [-0.002, +0.003] | -0.041 [-0.067, -0.024] | +0.062 [-0.023, +0.141] |
| pick vs s0, raw | -0.037 [-0.076, -0.001] | -0.000 [-0.002, +0.001] | -0.045 [-0.066, -0.028] | +0.055 [-0.031, +0.141] |

The pick is worth something over its own null (KID -0.041, cos +0.007), but training on finished draws costs more
pixel than the pick buys: both arms lose ~0.11 pixel_ens on the finished path, about what the finish's own artefacts
fed back as targets would cost. RAFT stays a deploy-time best-of-n; v1 runs from h2 with no `SYN`.
