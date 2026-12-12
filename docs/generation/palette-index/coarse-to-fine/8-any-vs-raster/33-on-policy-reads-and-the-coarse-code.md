# On-policy reads, local revision, and a coarse code that commits (2026-12-08)

previous: [What the carried map does](32-what-the-carried-map-does.md) · next: [B cooled and the sampler
re-swept](34-b-cooled-and-the-sampler-resweep.md) · [index](../8-any-vs-raster.md)

This part covers [todo/214](../../../../../todo/214-on-policy-a.md): a guarded multi-seed yardstick, GRPO's short
against long runs, and revision chosen by a critic. It then records a discussion with the owner about a
coarse-to-fine A with quantized codes, which became [todo/215](../../../../../todo/215-a-coarse-code-that-commits.md).
All reads use hold1 or its forks, B bmshare1 best, revise 0.3, and the 256-window bench.

## The yardstick, and a bug it found

- **One seed is too noisy to steer by.** A one-seed DINO read swings by about 0.8, while the gains sought are 0.2-0.5.
  In four runs, best.pt stayed at step 0.
- **`eval.guarded`.** It reads several seeds, and best.pt follows the mean DINO only while the other critics hold
  against the run's own step-0 read: pixel, stroke and struct AUC (+0.03), link share (±0.02) and regions (-5%).
  `grpo.py` uses 4 seeds; `train.py --guard` takes it too. `eval.evaluate` now reports regions per window.
- **The GRPO eval bug.** grpo1-3's in-run evals drew with revise 0 (`E.Spec()`). Their updates and the 8-seed reads
  used revise 0.3. So their curves, best.pt and the eval brake read a different draw. Fixed to `E.Spec(a=da)`.

## Regions, on the full links

`eval.evaluate` counts closed regions on the full deploy links. That count is not part 32's free-draw 138.

| A (8 seeds) | regions per window | per seed |
|---|---|---|
| real | 149.3 | |
| hold1 | 145.4 | 135.6 to 159.7 (`scratchpad/grpo1/read_hold1_now`) |
| grpo3 update 29 | 148.1 | |
| grpo3 update 133 | 147.1 | |

The shortfall on the deploy draw is about 4 regions (3%). The seed spread is far wider than that, so one seed never
shows it.

## GRPO: why short runs looked better than long ones

| A (8 seeds, 100-800) | updates | DINO | stroke | pixel | link share (real 0.722) | regions |
|---|---|---|---|---|---|---|
| hold1 | 0 | 6.792 | 0.636 | 0.738 | 0.724 | 145.4 |
| grpo1 last | 30 | 6.396 | 0.677 | 0.688 | 0.735 | |
| grpo2 last | 116 | 6.595 | 0.627 | 0.669 | 0.743 | |
| grpo3 best | 29 | 6.740 | 0.673 | 0.744 | 0.726 | 148.1 |
| grpo3 last | 133 | 6.967 | 0.671 | **0.664** | 0.734 | 147.1 |

grpo3's one-seed revise-0 curve read 6.33 / 6.59 / 7.52 at 30 / 60 / 120 min, while pixel AUC rose 0.68 → 0.81.

- **The short-run win was mostly not real.**
  - The curves read the wrong draw.
  - grpo3's 30-min checkpoint ties hold1 on 8 seeds (6.74 against 6.79; 3 of 8 seeds better), so its 6.33 was noise.
  - grpo1's 6.40 is the only short win left, from one run.
- **The long run is not only fooling its own critic.**
  - On the deploy draw, the pixel critic, a judge that plays no part in the reward, agrees with GRPO: 0.664 at
    update 133, the best of any A.
  - The 0.81 was the revise-0 draw.
  - What a long run buys is real local realism. What it costs is layout, which DINO reads: +0.2 DINO, with link share
    drifting up.
- **The answer:** GRPO with a ConvNeXt critic on 64 px windows optimises what that critic reaches, as rule 57
  predicts for adversarial fine-tuning. Local texture improves and layout slowly erodes.
- **grpo4 was parked** (owner, 2026-12-08: unlikely to change the picture). It was grpo3's recipe with guarded
  4-seed evals, a frozen step-0 critic beside the live one, and snapshots every 10 updates.
  `scratchpad/queue_grpo4_parked.sh` keeps it.

## Critic revision with block redraws (crev1)

`probes/palette/critic_revise.py`, `scratchpad/crev1`.

- **The critic.** A ConvNeXt-T map with a 4 × 4 grid of 16 px cells, trained on the pick7 pool. Held AUC 0.908.
- **The redraw.** Each round, B colours the draw and the chosen cell's links are hidden. A redraws them in their drawn
  context with the hole test's 32-step draw. 4 rounds, 1 cell a round.

| arm | seed 100 | 200 | 300 | 400 | mean DINO | regions |
|---|---|---|---|---|---|---|
| none (the deploy draw) | 6.690 | 6.732 | 6.753 | 7.135 | 6.828 | 143.3 |
| random cells | 7.556 | 7.994 | 7.630 | 7.613 | 7.698 | 147.5 |
| critic cells | 7.668 | 7.789 | 7.502 | 7.454 | 7.604 | 146.2 |

- **Random block redraws cost 0.87 DINO (worse on 4 of 4 seeds) while moving regions to real (143.3 → 147.5).** Pixel
  AUC moves both ways (mean 0.743 against 0.756).
- **Critic cells tie random ones** (7.604 against 7.698: 0.09, under the 0.2 rule, and 2 of 4 seeds each way are
  within 0.25), and lose to no revision on 4 of 4 seeds by 0.78. Pixel AUC 0.725 against 0.756. A 16 px critic map
  (held AUC 0.908 on whole windows) does not localise what to redraw. **Arm 3 closes**, and the per-link critic below
  is not built.
- **Why they could hurt (owner).**
  - A block redraw throws away the cell's right links along with its wrong ones.
  - Its first new links have no local detail around them, only a drawn surround.
  - The hole test filled the same 16 px holes as well as real (C2ST 0.502), but there the surround was real.

## Single links, chosen by A: refuted before a run

The owner's follow-up: redraw single links instead of blocks, and forbid the old value. A link is binary, so that
is a flip. The open question is which links to flip. The cheapest selector is A itself: hide a cell, read it in one
pass from its surround, and flip where A now disagrees most.

`probes/palette/flip_gate.py` (8 windows, CPU) asked whether that disagreement is stronger on A's draws than on the
real links:

| one 16 px cell | real links | A's draw |
|---|---|---|
| mean of the top 8 disagreements | 0.918 | 0.866 |
| share of links above 0.9 | 1.0% | 0.3% |

- **A disagrees more with the real links.** A one-pass guess is a blend (part 32), so its strongest disagreements are
  the real window's unpredictable detail. Flips chosen this way would mostly break correct links.
- **So the selector has to know something A does not:** a per-link critic. Its gate is the same table: its flags must
  fall on A's draws more often than on real links. It is worth building only if crev1's critic cells beat random
  ones; if a 16 px map cannot localise, a per-link map has less signal.

## A coarse code that commits (owner and Claude)

**The owner's idea.**
- The principled architecture is coarse to fine, with stages dedicated to layout and to detail.
- It is also the natural route to larger scenes that stay consistent.
- The trouble at coarse scale:
  - pixel colours mean nothing at that size;
  - high-dimensional features let a model hedge between layouts.
- So the coarse features should snap to points that each mean a concrete decision. One way: find windows with
  similar layouts (e.g. via the DINO clusters) and derive a coarse code that can mean all of them, so that
  quantizing commits to one real image.
- Separately: pixel art is drawn at many levels of detail, and the native pixel size normalises the grid but not the
  detail.

**What already exists.** The deploy chain is coarse to fine. arp3 draws a plan of DINO features per 4 px cell,
k-means quantized to 1024 codes (DiGIT's recipe, part 4). Then A draws links and B colours. What we have measured
about that coarse information:

| coarse information A gets | DINO | source |
|---|---|---|
| the window's own real plan (oracle, about 10 bits a cell) | 6.79 (floor 3.6-4.0) | 214 |
| arp3's drawn plan, T 0.8 | about 6.6 on two seeds | part 25 |
| the nearest train window's real plan, by caption | 8.0 | part 25 |
| a whole-window seed encoded from the real window (zseed1 post, about 11 nats) | 6.22, against 6.38 with zero | todo/212 |
| the real detail level as a token (det1, lone-pixel share) | 5.93, against hold1's 5.93 | part 24 |
| random real links given: 5 / 10 / 30% | gap closed 11 / 16 / 70% (an older A) | part 17 |

- **The coarse information A gets is the wrong kind, not too little.**
  - Plan codes fitted for semantics say what is where.
  - They do not say which boundaries close, the decisions that make the pixels agree.
  - A real plan from another window loses a full point. A plan has to fit its window, not only look real.
- **Hedging comes from the loss, not the representation.**
  - A regression on features averages the layouts.
  - Any coarse stage that samples commits, whether by discrete tokens with cross-entropy or by diffusion.
  - Inside A the same holds: one pass blends, and the carried map commits (part 32).
  - zseed1 fits this. Training against a target that agrees with a sampled seed gained 0.55 DINO over hold1,
    whatever seed is fed at draw time, but it merged regions (96 against 149).
- **The quantization should be fitted for sufficiency, not semantics.**
  - An encoder maps the real window to a coarse grid of discrete codes (VQ or FSQ, 8-16 px cells).
  - It trains jointly with A, which must rebuild the window from them.
  - A bottleneck learns what the owner's pair idea asks for. What similar windows share becomes the cheap code, and
    what tells them apart is left to the fine stage. Pairs from the DINO clusters could later add a contrastive term.
- **The catch: the decisions must be made somewhere.**
  - Codes that carry too much move the hard part into the prior.
  - The aim is the smallest code that turns A's job into what it already does perfectly: filling holes in real
    context (C2ST 0.50 at 16 px).
  - The prior over the codes would be arp3's recipe.
- **Detail level.**
  - It should be one per-window scalar (log regions, or mean region area), drawn first and read by every stage.
    Then the codes do not need to carry it, and larger scenes keep one style.
  - det1's oracle token (lone-pixel share) tied, so the scalar has to be a different one, or it only pays inside the
    coarse code.
- **The first read is an oracle.**
  - A given codes encoded from the real window must beat its 6.79 on the real plan by well over the noise (about
    0.3 on 8 seeds), or the idea ends before a prior is built.
  - zseed1's post read (+0.16 over zero, 32 dims) is the warning: a code A reads in training can still be ignored at
    draw time. A spatial code with a few bits a cell is the untested form.
- **An anchor ladder was proposed and dropped.** It was part 17's link ladder again: random real links barely help
  at 5-10%. Random links are a poor carrier of a layout, so that does not rule out a learned code.

## What the idea is, and two questions (owner and Claude, 2026-12-08)

**In one line: a spatial discrete latent for A, VQ-VAE with a prior.** An encoder squeezes the real window into a few
bits per 16 px cell, and A learns to rebuild the links from them. At deploy a prior samples the bits first, so the
layout is decided in a space built only for that decision, and A fills in detail.

- **Against coarse-to-fine masked diffusion.** A already unmasks links step by step. Two ways to add a coarse level:
  - unmask in a planned order in link space (a sparse layout-fixing set first). Nothing is learned for the level, and
    part 17's link ladder says single links carry a layout poorly;
  - a learned latent level (this idea): masked diffusion conditioned on sampled discrete latents, the VQ-VAE-2 or
    MaskGIT-with-a-coarse-tokenizer pattern. zseed1 was its continuous, one-vector-a-window form.
- **Why would A not use free information?** It is not posterior collapse: no KL term charges for the code, so in
  training it can only lower the loss. The risks are where it helps:
  - A rarely needs it. At 50 % hidden the visible links pin the window (the plan is worth 0.0002 BCE there). The
    encoder gets gradient only where context is missing, so the hide rate is the lever.
  - Training is not a draw. In training the code and the visible links agree; in a draw the visible links are A's own
    earlier choices, and A may follow them over the code. That fits zseed1 (lower loss, +0.16 in the draw).
  - A starts as hold1 with a zero-start input for the code, a good optimum that does not need it.
  So the question is whether the code is redundant with the links everywhere but a draw's first steps, and whether
  those steps decide the outcome. The oracle read tests that.
- **One coarse level or several.** With the plan the chain already has three (code 16 px, plan 4 px, links; cq2 has
  two).
  - More levels: smaller decisions per level so each prior is easy (VQ-VAE-2, VAR's next-scale prediction); the route
    to consistent large scenes; errors fixed at the next level.
  - Against: a training stage and a prior per level; prior mismatch compounds; a bottleneck splits information between
    levels uncontrolled, so failures are hard to read; a 64 px window has little room (one level above 16 px is one
    cell, zseed1 again).
  - Already in hand: nested channels order one level coarse to fine (ChannelTok: early channels carry global
    structure), and a prior can draw them in that order. VAR's one model over all scales is the cheap way to add
    levels later.
  - **Decision: one level until the oracle answers.** If the code is redundant at 64 px, more levels do not fix that;
    if it pays, add levels with larger scenes.
