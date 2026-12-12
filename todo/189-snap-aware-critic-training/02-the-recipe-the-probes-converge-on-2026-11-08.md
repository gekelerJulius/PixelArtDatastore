# The recipe the probes converge on (2026-11-08)

previous: [189. A critic-trained student whose gradient survives the snap: what it needs, and the
options](01-189-a-critic-trained-student-whose-gradient-surviv.md) · part 2 of [189. A critic-trained student whose
gradient survives the snap: what it needs, and the options](../189-snap-aware-critic-training.md) · next: [v3 hour 1
(2026-11-09): the averaged pixel pull is the wrong direction; the line is
closed](03-v3-hour-1-2026-11-09-the-averaged-pixel-pull-is-th.md)

Gaps here are the head's reals-to-draws distance on its own val split, **23.5 r**. The "~10 r" written above came
from scene128's best-of-16 shift and undercounts it, so "5x the gap" above reads about 2-3x, and A3's +35 about 1.5x.

What each finding rules in or out:

| finding | consequence |
|---|---|
| sub-palette-step gradient is erased by the snap (+10.8 r -> +1.3 finished) | the gradient flows through a soft palette assignment (A1/A2), never straight-through |
| the frozen head is gamed in palette space (+65), per region (+35), and after 3 refits with replay (+48, same speckle) | **no frozen-feature critic is a gradient source**, DUO's `sig` heads included |
| a 32 px CNN retrained on 16 exploits is no longer gamed by a fresh attack (+0.59 -> -0.04 gaps) | a critic whose features train closes its own exploit in one round: the gradient comes from those |
| best-of-16 by the head: SigLIP -0.045, KID -0.043, R@1 +0.172, pixel inside zero | the head is a sound **ranker**; ranking moves content, not the pixel tell, which is in every seed |
| best-of-n costs 0.35 s a draw | best-of-16 at deploy is 6 s, inside the 1 min budget, so ranking stays in deploy too |

**v1 is sduo4's own DUO run with three changes** (`scratchpad/v1.sh`): `DUO_W=0,1` (the frozen-SigLIP critic off),
`DUO_SOFT=0.5` (new in `probes/student.py`: the critics' gradient goes through a softmax over the finished draw's
colours, while the value stays the finished draw), and the RAFT picks as `SYN`. sduo4 already has live critics,
replay, R1, `DUO_FLOOR=1` and LR 1e-5. Its hour-2 notes record both critics at 0.98-1.00 for the whole hour while
pixel got worse (0.586 -> 0.625). That is the straight-through erasure measured above. If v1 beats sduo4 h2, the
control is the same run at `DUO_SOFT=0`, to split the soft snap's share from dropping `sig`.

**v1 in detail:**
* *Generator*: sduo4 h2, or raft1_pick if it beats its control. Trained by `probes/student.py` as now: flow loss on
  reals (the anchor) plus SYN rows of the head's picks (C).
* *Adversarial term*: non-saturating loss from live critics on a short rollout's last x0 (`gen/rollout.py`'s grad
  step), passed through a straight-through Gumbel / soft palette snap (A2: the value the critic sees is deploy's hard
  draw, the gradient is the soft one), then the finish. lambda small enough that the flow loss stays the larger term.
* *Critics, all trainable, none frozen*: the pixel CNN (B4) on native crops, and DUO's `col` histogram critic. Every
  step, no accuracy gate, critic lr above the generator's (B1), batch >= 16 plus a 512-fake replay (B2), R1 on reals
  and in-medium augmentation (B3): `gen/critics.py` and `gen/critic_step.py` already do this for Iris, without `sig`.
* *Head*: ranking only. It picks the SYN rows, is refitted on each round's draws, and does best-of-16 at deploy.
* *Watch*: the attack probe on every critic checkpoint, and the bench every 30 min, finished and raw. Critic loss
  falling against a flat bench stops the run.

**Gate before booking v1** (CPU, queued behind the joint rounds: `W_HEAD=0 probes/critic_joint_rounds.py`, log
`logs/critic_pixonly_rounds.log`): the same rounds with the pixel CNN as the only target. Green: the fresh gain stays
under ~0.5 gap from round 1, the gain carries to an independent CNN never shown an exploit, and by eye the attacked
draws are cleaner (flatter fills, fewer orphans), not speckle. Visibly worse but scored real means the CNN is too
narrow: swap in DUO's ResNet-18 `pix` with R1 and re-probe before building.

**Result (2026-11-09): red for c2st's 32 px CNN.** Gains in gaps of the CNN's own reals-to-draws margin:

| round | pixel gain | independent CNN | by eye (`scratchpad/critic_pixonly_{round}_{k}.npy`) |
|---|---|---|---|
| 0 | +2.43 | +0.42 | speckle over everything |
| 1 | +0.36 | +0.43 | structure kept, dither / checker texture laid on |
| 2 | +0.87 | +0.40 | washed-out new colours, checker in the flats |
| 3 | +0.21 | +0.28 | closest to the draw yet, still noisier: the night sky's stars gone to texture |

The numbers settle (round 3 under the bar, and it carries), but every round's edit is *worse* by eye: the critic
learns to stop rewarding the last texture, not to point at a cleaner picture. A 32 px crop counts dither as real
and cannot see whether it belongs. Re-probe queued on the card after RAFT: `CRITIC=r18 FULL=1 DEV=cuda W_HEAD=0`
(DUO's 64 px ResNet-18 with R1, plus its whole-picture critic), log `logs/pad-job-critic-r18.log`, same gate.

**Re-probe (2026-11-09): the same failure.** (The reading below - "the gate is the wrong instrument" - was wrong;
v1 hour 2 made the probe's tiled motif in training. Kept so the mistake is on record.) r18 + full: round 0 +1.97 gaps
(independent r18 +1.03), every draw tiled with one glyph-like motif; round 1 +0.76 (independent +0.69, last round's
exploit -0.77), noise laid over every surface. Two critics of different size and reach fail identically, which says
the probe measures adversarial robustness: ten free per-pixel steps at LR 2 over the draw's own palette find a
texture any undefended CNN scores real, as they would on ImageNet. A generator cannot spend that freedom: its edit
is shared across every prompt and held to the data by the flow loss and the anchor. Stopped after round 1 (the
independent critic is the same pretrained r18 on another seed, so its +0.69 is the same blind spot, not signal).
v1 is the cheaper test of the question that matters, whether the generator's draws get cleaner: started from h2
with no `SYN` (RAFT above), `scratchpad/v1.sh`, log `logs/pad-job-v1.log`, judged hourly by bench and by eye.

**v1 hour 1** (AUC differences against h2, positive = easier to tell from the reals):

| path | pixel_ens | siglip | kid | R@1 |
|---|---|---|---|---|
| finished vs h2g | +0.055 [-0.004, +0.115] | +0.015 [+0.006, +0.028] | +0.071 [+0.058, +0.085] | -0.062 [-0.156, +0.023] |
| raw vs h2 raw | -0.051 [-0.110, +0.008] | +0.003 [+0.000, +0.007] | +0.089 [+0.072, +0.106] | -0.117 [-0.203, -0.031] |

The pixel critic alone moves raw pixel a little and pays for it in content (KID, R@1); the finish undoes the pixel
gain. `acc_pix` sat at 0.90-0.93 by the end, above `DUO_ACC`'s band, so the critic leads, as in sduo4's hour 2. By
eye: no speckle (the probes' failure did not happen), more shading bands and detail, one backdrop flattened to white
line work. Hour 2 decides: content still sliding means v1b, `DUO_W=1,1` with `DUO_SOFT` (SigLIP's critic as the
content anchor; against sduo4 that isolates the soft snap).

**v1 hour 2: the generator found the probe's exploit.** Stopped.

| path | pixel_ens | siglip | kid | named | R@1 | cos |
|---|---|---|---|---|---|---|
| finished vs h2g | +0.206 | +0.019 | +0.212 | +0.077 | -0.297 | -0.030 |
| raw vs h2 raw | +0.099 | +0.004 | +0.256 | +0.001 | -0.281 | -0.030 |

By eye: a pastel and cyan wash, the night scene turned to day, and one blob-and-cap motif tiled across every draw.
That is round 0 of the r18 probe, reached by a generator in 3,600 s. `lam_pix` swung 0.02 to 0.98 (spikes to 2.31)
while `acc_pix` rose 0.835 to 0.94: the controller kept pushing harder against a critic that was winning, and the
cheapest way to move it was a shared texture. So the probe was right. A shared edit across prompts is no defence,
because the exploit *is* prompt-independent. A live CNN as the only adversary is ruled out; anything that keeps one
needs a content anchor beside it (SigLIP's critic, v1b) and a cap on `lam_pix`. v1b: `DUO_W=1,1 DUO_SOFT=0.5` from
h2, `logs/pad-job-v1b.log`; against sduo4's own hour 3 (both critics, hard snap) it isolates the soft snap.
`lam` is not a free weight: each term's gradient is rescaled to `DUO_W` x the flow loss's norm, times a gate that
is 1 once the critic's accuracy passes 0.6. So at `DUO_W=1` the pixel critic pulls exactly as hard as the whole data
anchor for as long as it is winning, and `lam_pix`'s swings are the critic's gradient norm, not the controller
pushing harder. If v1b slides too, the next arm is v1c, `DUO_W=0.3,0.3`, where the flow loss outweighs both critics.

**v1b hour 1** (both critics, soft snap; same columns as above):

| path | pixel_ens | siglip | kid | named | R@1 | cos |
|---|---|---|---|---|---|---|
| finished vs h2g | -0.026 [-0.092, +0.036] | +0.002 | +0.013 [+0.005, +0.022] | +0.048 [+0.019, +0.080] | -0.023 | -0.002 |
| raw vs h2 raw | **-0.111 [-0.182, -0.037]** | +0.000 | +0.010 | +0.000 | +0.000 | -0.002 |

Raw pixel moved more than v1's hour 1 did, and content held. So SigLIP's critic does anchor content. By eye it is
mixed. Flats turn to mottled blobs: the robot's streaked backdrop became a cell pattern, and the nebula went to red
blobs. The forest went softer. That is the first hint of the texture route, so hour 2 is the test. More mottle or
named sliding means v1c.

**v1b hour 2: v1's slide, slower.** Stopped.

| path | pixel_ens | siglip | kid | named | R@1 | cos |
|---|---|---|---|---|---|---|
| finished vs h2g | -0.031 [-0.097, +0.037] | +0.003 | +0.018 [+0.008, +0.027] | +0.027 | -0.086 [-0.180, +0.000] | -0.008 [-0.013, -0.003] |
| raw vs h2 raw | -0.059 [-0.115, -0.005] | -0.001 | +0.014 | +0.000 | **-0.133 [-0.219, -0.055]** | -0.010 [-0.016, -0.005] |

The raw pixel gain halved from hour 1, and R@1 fell significantly. By eye: the mushroom's background became brown and
red block noise, the robot's backdrop pink blobs, the nebula washed toward pastel and cyan, and the forest split by a
hard horizontal seam. `acc_pix` 0.96 at the end, the same climb as v1. So SigLIP's critic slows the texture route but
does not stop it at `DUO_W=1`. Why the live critic does not save it: it is winning (accuracy above 0.9), but its
gradient is the cheapest local change that reads as real to *this* critic, and it lags one step behind. It is per-image
and unconditional, so a shared texture and a pull toward the corpus's typical look are free. And `lam` rescales a
saturating critic's shrinking gradient back up to the flow norm. v1c: `DUO_W=0.3,0.3` from sduo4/h2 (not v1b/h1, which
already carries the mottle), `logs/pad-job-v1c.log`.

**v2, content**, if v1 closes pixel and SigLIP stays: a content critic with trainable features. Either B5, the
student's own backbone at noisy states with a projection head on the caption, or LoRA on DINOv3-S / SigLIP's last
blocks. Same gate: `critic_joint_rounds.py` with it in the head's place, fresh gain under 1 gap within 3 rounds,
no speckle or camouflage.

**Branches already in flight:**
* *Joint rounds 2-3*: head share stays near +2 gaps (expected) confirms "ranking only". Below 0.5 would mean a live
  pixel critic polices the head, and EAM on the head becomes a v1.5 option at small weight.
* *RAFT round 1*: pick beats s0 on SigLIP/KID/R@1 means C carries content, and RAFT rounds keep running between v1
  blocks. pick = s0: check the SYN match count, try once at a higher `SYN_P`, else move v2 forward. Both arms worse
  than h2: drop SYN from v1, keep best-of-n at deploy.
* *v1 itself*: pixel falls but draws get noisier means the critic is gamed (stronger CNN, smaller lambda, A4's budget
  on the step). Nothing moves means lambda is drowned by the anchor, or the critics win too easily: check the
  generator loss is not flat.

**v2 (owner, 2026-11-09): v1c's weights + the prompt critic + an accuracy-driven critic schedule.** v1c gets one hour
and a bench, and is then stopped either way. v2 takes the second hour: `DUO_W=0.3,0.3 DUO_MAT=0.3
DUO_SCHED=1,8,0.2,2` (`scratchpad/v2.sh`), from v1c/h1 if its hour is clean, else from sduo4/h2. `DUO_MAT` is
iris_caption's W_MAT ported to the student. It is a projection critic on SigLIP2's pooled vector against the student's
caption tokens, relative to a wrong caption, so a look shared by every prompt (v1's motif, night to day) cancels in it.
`DUO_SCHED` sets each critic's steps (1-8) and LR (0.2x-2x its own) from its accuracy, through `duo_effort`. Effort is
1 at chance, 0.6 at 0.6, 0.3 at 0.85 and 0 from 0.95. Yardstick: R@1 and cos back to level with sduo4_h2 while the raw
pixel gain holds. Log `acc_mat` / `mat_r` must show it reading the prompt (mat_r above 0.6).

**v1c hour 1** (`DUO_W=0.3,0.3` from sduo4/h2; same columns): finished +0.017 [-0.048, +0.078] pixel, +0.016 kid,
R@1 -0.023, cos -0.001. Raw **-0.060 [-0.114, -0.008]** pixel, R@1 -0.062 [-0.148, +0.016], cos -0.003. Prompt following
held, and the raw pixel gain is half of v1b's hour 1. By eye it is mixed. The mushroom's background is clean, but the
robot's backdrop became a mosaic of large squares (the texture route in a new shape), the nebula is speckled, and the
snow scene's subject shrank. Stopped at the hour as planned. v2 starts from sduo4/h2 too, so v2 against v1c isolates
the prompt critic and the schedule. v2 at launch: `mat_r` 0.75-0.88 (it reads the prompt within 40 steps), `acc_mat`
0.65-0.70, `n_pix` 3. The step is **3.3 s against v1c's 1.65**: the pixel critic's 3 steps and the prompt critic's
4-5, each with its own SigLIP forward. Reusing step 0's pooled vectors for the prompt critic's extra steps would cut
most of the second half.

### v2 hour 1 (2026-11-09): worse than v1c, stopped

Columns: pixel_ens, siglip, kid, named, R@1, cos.

| | pixel | siglip | kid | named | R@1 | cos |
|---|---|---|---|---|---|---|
| finished vs sduo4_h2g | +0.088 [+0.038, +0.136] | +0.005 | +0.019 [+0.011, +0.029] | +0.023 | -0.070 [-0.141, +0.000] | -0.004 [-0.008, -0.000] |
| raw vs sduo4_h2_raw | -0.004 [-0.063, +0.055] | +0.001 | +0.017 [+0.007, +0.032] | +0.000 | -0.023 | -0.002 |
| raw vs v1c_h1_raw | +0.055 [+0.002, +0.109] | +0.002 | +0.004 | -0.000 | +0.039 | +0.001 |

- **MAT did not hold the prompt**: R@1 still fell 0.070 on the finished draws.
- **Pixel lost v1c's raw gain.**
- **SCHED left every critic at 0.93-0.996**, which is still winning.
- By eye (`v2_h1_cmp.png`):
  - speckle in the nebula
  - cross-hatching on the robot backdrop (v1c's mosaic in another form)
  - the snow scene is no better than sduo4's
- **Across all four arms (v1, v1b, v1c, v2), the adversarial finetune from sduo4/h2 has not beaten sduo4/h2.**
- **Damping the critic** (fewer steps, lower LR) **does not bring accuracy down.** The generator's adversarial step is
  too weak or too noisy to close the gap.
- Next: the DUO_GNS probe on v2/h1 tells which of those two it is.

### Gradient-noise probe on v2/h1 (2026-11-09)

- **Setup:** `DUO_GNS=32` on v2/h1 with v2's env, weights and critics frozen. Each step draws its own sub-batch.
- **What was compared:** the gradient direction of each term, step against next step and summed even steps against
  summed odd steps (16 each).

| term | step-to-step cos (mean of 32) | 16 vs 16 summed |
|---|---|---|
| flow | 0.186 | 0.547 |
| pix | 0.072 | 0.497 |
| sig | 0.015 | 0.084 |
| mat | 0.009 | -0.098 |

- **Pixel critic:** it has a consistent direction that one step's 1-4 draws bury in noise. 16 steps recover it to the
  flow loss's own level.
  - The half-split agrees with the noise model n·r/(1+(n-1)r) = 0.55.
- **SigLIP and prompt critics:** nothing comes out at 16 steps.
  - Predicted from their r: 0.20 / 0.13.
  - Measured: 0.08 / -0.10.
  - So their pull in v2 was in effect a random walk at 0.3x the flow norm. That fits the speckle and the R@1 slide.
- **CFG** does not change this. Its two branches are the same draw, not independent samples, and the 4/-3 split partly
  cancels.

### v3 (launched 2026-11-09): pixel critic only, its pull averaged

- **Settings:** `DUO_W=0,0.3`, `DUO_EMA=16` (unit-direction EMA before lam), `DUO_SCHED=1,8,0.2,2`, no MAT.
- **Start:** sduo4/h2 (T0 100802), H_END=1.
- **Hypothesis:** v1c's R@1 loss and mosaic were the noise, not the direction.
- **Yardstick:** raw pixel at least v1c's -0.060 vs sduo4_h2_raw, with R@1 and cos not worse.
- **By-eye watch:** check whether the mosaic on the robot backdrop is gone. If the consistent direction *is* the mosaic,
  averaging will make it worse, and that rules out the pixel critic's gradient itself.
