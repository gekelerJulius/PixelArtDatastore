# A's carried soft map: memory between draw steps

[Part 20](20-train-deploy-audit.md) listed A's self-conditioning as mismatch 3. Here it is read out in full
(2026-11-21 and 11-22): how it works, what `scratchpad/queue_soft1.sh` measured, why it may help, and the variants
the owner and I want to try. The sampler code is `links_mdm3.py` (`loss`, `draw`) and `link_ladder.py`
(`draw_kept`). The reads are `probes/palette/soft_off_read.py` and `probes/palette/soft_warm_read.py`.

## How it works

A sees five input maps on the 64×64 grid: the link values times known (`lk·kn`), the known flags (`kn`), the
inside flag, and with SELF=1 the **soft map**, four channels of link probabilities. The plan cells, the colour count
and the region features enter elsewhere. A hidden link's own value is never an input: it reads 0 in `lk·kn` and in
`kn`. What A knows about it comes from its neighbours, the plan, the count, and the soft map.

- **Training.** Each window hides a random share of its real links (rate skewed high by RP=3). In half the batches
  the soft map is all zeros. In the other half A first makes one gradient-free pass at the same mask with soft at
  zero, and soft is `sigmoid(that pass) · (1 − kn)`. The trained pass sees that. So training only ever shows
  "my own first guess, made from exactly the context I have now".
- **Sampling.** A random order fixes which links each step commits (the sq schedule, 512 steps). Each step:
  1. A runs on every still-hidden link, not only the ones due, with the current `lk·kn`, `kn` and the previous
     step's soft map.
  2. The soft map is replaced by the new probabilities × (1 − kn). It is overwritten, not averaged.
  3. Only this step's links are drawn, each a Bernoulli from its probability. The rest keep only their probability.
  4. `kn` gains the committed links.

  A link committed at step 6 is drawn from p6 = A(K6, soft = p5). p5 saw p4, and so on back to step 0. The guesses
  are a recurrent chain: each is A's revision of its previous guess with a little more committed context.
- **Where it differs from training.**
  1. **Chained against first guess**, the large one. From step 1 on, the soft map comes from a pass that itself
     had a soft input, hundreds of steps deep. Training never shows that.
  2. **One step stale**: p5 was made at K5, not K6. That is about 1/512 of the links at 512 steps.
  3. **Just-committed links** keep their pre-commit probability while marked known (part 20, mismatch 4).

## What soft1 measured

RP=3 best.pt at 45852, real plans, seed 0, 512 steps, B at 16 steps. The sq-deploy row is `scratchpad/sched3`.

| schedule | soft map | DINO FD | CLIP FD | struct AUC |
|---|---|---|---|---|
| sq | carried (deploy) | **6.47** | **2.93** | **0.660** |
| sq | carried until 71% of links are committed, then fresh | 6.54 | 3.12 | 0.669 |
| sq | fresh: a soft-free pass, then one on its map, each step (as trained) | 14.97 | 4.51 | 0.712 |
| sq | off (zeros, the other half of training) | 18.64 | 5.27 | 0.729 |
| linear | carried (deploy) | 10.34 | 3.25 | 0.649 |
| linear | fresh | 14.85 | 4.67 | 0.692 |
| linear | off | 19.82 | 5.55 | 0.715 |

- **The gain is memory, not compute.** A second look at the same mask (fresh) takes DINO FD from 18.6 to 15.0,
  about 30% of the effect. Carrying the map from step to step takes it from 15.0 to 6.5, the other 70%.
- **Committing late pays only with the map.** sq beats linear by 3.9 with the carried map and by 1.2 without it.
  sq commits about one link a step for its first ~16 steps and 1% of the links by step 50 (159 of ~16,000), so it
  has a near-empty start where the map forms. Linear commits ~31 links every step from the first.
- **The early chain is what matters.** Switching to fresh guesses after 71% of the links ties the full chain.
- The sampler that matches training (fresh) is far worse, so the fix is to train on the chain, not to change the
  sampler.
- **The map costs L corners.** `probes/palette/shape_stats_read.py` (pixel L corners drawn / real; the 2×2
  partition critic's CV AUC on the final images, C 0.01):

  | schedule | carried | carried, then fresh | fresh | off |
  |---|---|---|---|---|
  | sq | 0.82 / 0.729 | 0.82 / 0.734 | 0.91 / 0.632 | 0.96 / 0.688 |
  | linear | 0.95 / 0.641 | | 0.96 / 0.629 | 1.03 / 0.696 |

  The sq chain draws a fifth fewer L corners than real, and the 2×2 critic reads it. Switching to fresh late does
  not restore them, so the deficit is set early. The chain trades a large global gain for a local shape tell. It
  fits theory 2 in part: the chained guesses lean too hard toward smooth, straight boundaries. A trained on the
  chain should learn calibrated guesses under it; soft2 reads corners and the 2×2 critic for every arm.

## Why it may help: three theories

1. **A sketch that breaks the tie between layouts.** Within one step every committed link is an independent
   draw. With no memory, only the committed links tie the layout together. Early on, when most links are hidden,
   A's guesses average over every layout that still fits (a boundary here, or two pixels over), and independent
   draws from that average mix them. A carried map lets A lean toward one layout and keep leaning, so the
   uncommitted part of the image holds a consistent sketch that commits fill in. A fresh guess is rebuilt from the
   committed links each step and has nothing to lean on. This fits the 70/30 split.
2. **Sharpening only.** The chain may just make the guesses more confident, like a lower temperature on hidden
   links. That would be the boring answer. Temperature acts on each link alone and cannot make a layout coherent,
   so I expect it to fall short. soft2 tests it.
3. **The map spreads each commit's consequences.** Commits are the only random decisions. Each pass lets the map
   take in the last commits before the next are drawn. The owner's settle schedule (below) tests this directly.

## Variants

Ranked by expected quality. Deploy cost is A's passes. A is 64 px and draws in seconds, well inside the budget.

- **Train A on the chain** (the fix for mismatch 3). Start k steps back from the training mask on a smaller known
  set, run k gradient-free chained passes (committing real links between them), and train the last pass on that
  map, with soft · (1 − kn). Cost: today's step is about 1.17 units (one pass with gradient, a gradient-free pass
  half the time); this is about 1 + k/3, so 2× at k = 4. A warm-started fine-tune of a few hours.
  - **Depth caveat.** At deploy the state is hundreds of steps deep; training unrolls a few. The hybrid arm says
    the early chain matters most, and RP=3 already weights training toward the high-hide masks where it acts. If
    k = 4 is too shallow, some unrolls start from an empty mask with large strides. soft2's diagnostics show how
    fast the map settles.
- **Carry A's hidden state, not only four probabilities** (owner agreed 2026-11-22). The map holds marginals: it
  can say a link is likely, not that two links go together or where a boundary is planned. Adding the previous
  step's transformer tokens (A's 32×32 grid) to this step's tokens carries A's actual plan. This is latent
  self-conditioning from Recurrent Interface Networks (Jabri, Fleet, Chen 2023). The new layer starts at zero, as
  the count embedding did, so the fork begins identical to A. It trains on the same unrolled chain and starts from
  the chained-soft fine-tune. No extra deploy passes. If memory is the lever, a richer memory should gain more.
- **Carry a hard sample.** Each step, draw every hidden link and feed that draft back. A draft is one coherent
  layout, which marginals cannot express. It is cheaper than the latent and is meaningless untrained, so it is an
  arm beside the latent fork.
- **Warm-up: W passes that commit nothing** (owner). The map forms everywhere before the first commit.
  - Risk (owner): with nothing known, every input but the map is fixed and the passes are deterministic. The map
    converges to one fixed point per plan and count, the average of every layout still possible, and no
    randomness enters until commits start. It can help only as far as the plan already constrains the layout,
    and it may narrow variety (watch dino_probe and the map's entropy).
- **Settle: k passes that commit nothing after every commit step** (owner). Commits are the random decisions; a
  settle pass lets the map take in their consequences before the next decision. This answers the warm-up risk:
  the map settles around actual commits, not around the average. It is the sharpest test of theory 3. Its
  equal-cost control is the same schedule at (k + 1) × 512 steps with commits spread thinner. An older A gained
  from more steps (part 19's sweep: 512 steps 17.5, 1024 steps 14.9 DINO FD), and settle asks whether that gain is
  the passes or the thinner commits.
- **Settle or warm-up with the latent carry.** Both should gain more with a richer state, since there is more to
  settle. The trained chain must then include commit-free transitions, so training matches the sampler.
- **A window of the last 5 maps, or an EMA.** At 512 steps consecutive masks differ by about 1/512 of the links,
  so the last map is already close to an average of the recent ones. Expect a tie. Neither adds information A
  lacks.
- **Commit order by confidence** (MaskGIT style), using the map as a free confidence score. That changes the masks
  A sees from iid to structured, a new mismatch unless trained for. Low.

## What runs: soft2 (zero-train)

`scratchpad/queue_soft2.sh`, after colour1, before B resumes. RP=3 best.pt, real plans, seed 0, about 7 min per
512 passes. Every arm logs, at about ten points in the draw, the fed map's entropy over the hidden links and the
share of hidden links whose leaning (p > 0.5) matches the value finally drawn: how early the layout is decided.

| arm | passes | tests | expected |
|---|---|---|---|
| sq | 512 | repeat, with diagnostics | 6.47 |
| warm:64 + sq | 576 | 64 commit-free passes first | small gain or tie (sq starts near-empty already) |
| settle:1 + sq | 1024 | one commit-free pass after each commit step | gain, if theory 3 holds |
| sq | 1024 | settle:1's equal-pass control | gain from more steps |
| sq, reset:4 / 16 / 64 | 512 | the map zeroed every P passes: how deep a chain must be, so the unroll k to train | a curve from 15.0 toward 6.5 |
| warm:256 + sq | 768 | whether a longer warm-up pays | tie with warm:64 |
| settle:3 + sq | 2048 | more settling | more gain than settle:1, if it is real |
| pow:3 | 512 | commits later than sq throughout (256 links by step 128 against 1016) | maybe better |
| off at T 1.0 / 0.7 | 512 | is it only sharpening (theory 2)? | cooling stays far from 6.5 |
| stale / ema:0.9 / sharp:0.5 | 512 | the fed map's form | ties |

- **If settle beats its control:** the gain is settling, not step count. Adopt it as the schedule and train the
  chain with commit-free transitions in it. Run a second seed first.
- **If settle ties its control:** passes per commit is what counts. Pick the cheapest of the two shapes.
- **If warm-up gains:** combine it with settle and check diversity.
- **If cooling alone gets near 6.5:** the map is sharpening. A temperature schedule is the cheap fix, and the
  latent carry drops in rank.
- **Then, with training:** the chained-soft fine-tune, then the latent fork warm-started from it, judged at the
  winning schedule under the stall rule, plus a check across seeds for diversity.

### What soft2 measured (2026-11-22, seed 0, RP=3 at step 45852, B at 16 steps)

| arm | passes | DINO FD | CLIP FD | struct AUC | pixel L corners / real | 2×2 critic AUC |
|---|---|---|---|---|---|---|
| sq, carried (deploy) | 512 | 7.22 | 3.25 | 0.633 | 0.777 | 0.754 |
| warm:64 / warm:256 | 576 / 768 | 6.44 / 6.86 | 2.97 / 3.02 | 0.649 / 0.641 | 0.844 / 0.785 | 0.714 / 0.738 |
| settle:1 / settle:3 | 1024 / 2048 | 6.59 / 6.20 | 3.11 / 3.04 | 0.635 / 0.644 | 0.802 / 0.781 | 0.750 / 0.740 |
| sq, equal-pass control | 1024 | 6.32 | 2.78 | 0.656 | | |
| pow:3 | 512 | 6.31 | 3.10 | 0.650 | 0.793 | 0.741 |
| reset every 64 / 16 / 4 | 512 | 7.45 / 8.97 / 13.97 | 3.10 / 3.42 / 4.27 | 0.665 / 0.680 / 0.687 | 0.821 / 0.843 / 0.921 | 0.716 / 0.675 / 0.632 |
| stale | 512 | 6.97 | 3.14 | 0.661 | 0.822 | 0.724 |
| ema:0.9 | 512 | 11.39 | 3.57 | 0.689 | 0.996 | 0.622 |
| sharp:0.5 | 512 | 8.98 | 3.51 | 0.695 | 0.622 | 0.865 |
| off, T 1.0 / T 0.7 | 512 | 18.38 / 10.11 | 5.25 / 4.67 | 0.740 / 0.884 | 0.972 / 0.412 | 0.688 / 0.913 |

- **The seed noise is wide.** soft1's identical carried arm read 6.47 against 7.22 here, so one seed resolves about
  0.7 DINO. off replicates (18.38 against 18.64).
- **Memory carries the gain, with a clean dose response.** Clearing the map every 4, 16 or 64 steps reads 13.97,
  8.97 and 7.45, and the full chain reads 7.22. Theory 3 (the map spreads each commit's consequences) and theory 1
  (a sketch) survive; theory 2 (only sharpening) is out: cooling without the map reads 10.11 with twice real's
  single-pixel share, and sharpening the map hurts (8.98).
- **The map's form as trained is the right one.** Smoothing it over steps (ema, 11.39) and sharpening it (8.98)
  both lose. Leaving it stale on just-committed links ties.
- **Passes matter a little, schedule shape no more.** settle:3, sq at 1024 and pow:3 read 6.2 to 6.3, about 0.6
  below the two-run baseline mean (6.85), one seed's noise. Settle ties its equal-pass control, and warm-up passes
  barely move the map (entropy 0.74 to 0.70 bits). pow:3 costs nothing; a second seed decides it.
- **The corner tell goes with the gain.** Every map arm draws 0.75 to 0.84 of real's L corners against 0.97 off;
  the arms that restore corners (ema, reset:4) lose FD. chain1 is the test of whether training under the map fixes it.
- **B with touching-region merges forbidden** (`b_forbid_read.py`, on sched3's fixed links) reads 6.79 at 16 steps
  and 6.52 at 256, against 6.47 and 6.63 without. FD ties, so B's merges were neither hiding A's cuts nor a visible
  tell. The forbid removes the 1% merges at no cost and becomes the deploy default.

## The chained fine-tune: chain1

`probes/palette/chain_soft.py`, queued after soft2 (`scratchpad/queue_chain1.sh`, handoff
`scratchpad/handoff_chain1.sh`), then B resumes. It replaces the k-pass unroll above with persistent chains, which
are cheaper and as deep as the draw.

- A pool of 16 batches of real windows. Each window walks from an empty mask to full along the sq schedule in 32
  visits; visit j sits at draw step 512 (j/32)^P. P = 1 gives the hide shares deploy's passes see, and P = 2 crowds
  the visits into the near-empty start.
- One visit is one training pass. Its known links are real (teacher forced), and its soft map is the one the window's
  previous visit made. That pass is the gradient pass, and its output becomes the next visit's map. So a step costs
  one pass, less than today's 1.17, and the chain is as deep as the window's visits.
- The cost is data: each window is used 32 times, so a step sees 1/32 of the distinct windows a plain step does. The
  held BCE (still the plain loss at a fixed rate, so it stays comparable) watches for overfitting.
- RP=3 best.pt resumed, 4 train-hours, hourly evals on sq 512, under the stall rule. If soft2's reset arms show the
  map needs a chain deeper than about 32 passes, chain1 restarts with more visits.
- **Expected:** a gain beyond 6.47 DINO FD, and L corners toward 1.0, since A learns calibrated guesses under its own
  map. If the corners stay at 0.8, the tell is the commits' teacher forcing, and the next arm commits A's own
  samples in the chain.

### What chain1 measured (2026-11-22, seed 0, stopped at 300 train-min)

| | DINO FD | CLIP FD | struct AUC | held BCE 50% | link L corners | pixel L corners | 2×2 AUC |
|---|---|---|---|---|---|---|---|
| parent (RP=3, 45852) | **7.11** | 3.35 | **0.652** | **0.0581** | **0.791** | **0.816** | 0.728 |
| chain1, 240 min | 7.79 | **2.91** | 0.692 | 0.0614 | 0.758 | 0.784 | 0.700 |
| chain1, 300 min | 8.34 | 3.10 | 0.702 | 0.0623 | 0.783 | 0.795 | **0.688** |

- **Training on the carried map does not gain.** DINO and struct worsen at both evals, and the corners stay at
  0.8, so A does not learn calibrated guesses under its own map. The 2×2 critic reads a little less (0.73 to 0.69),
  but the image critics read more.
- **The held BCE rose twice while the train loss fell** (0.18 to 0.16): the stall rule's override, so chain1 was
  stopped. Each window is used 32 times, which is the data cost named above. The plain loss is the held one, so part
  of the rise is the task moving away from it.
- The parent itself drifted after its best: RP=3's later evals read DINO 7.27 to 7.90. One-seed noise is about 0.7.
  So 7.79 is inside that drift, and 8.34 is beyond it.
- The sheet shows no new failure: the same content, the same noisy fragments in the busy windows.
- **Next:** a richer memory under the plain loss, not more training on the map.

## The latent carry: latent1

`probes/palette/latent_carry.py` wraps any A trainer or reader (`latent_carry.py <script.py>`). The last block's
tokens ride with the soft map into the next pass, through a zero-initialised LayerNorm + Linear added to block 0's
input. A pass with a soft map uses the carry, and a pass without one does not. Training is the plain SELF loss: its
second pass carries the first pass's tokens, as RIN does. The draws carry the previous step's tokens, as they carry
the map. The fork starts identical to its parent (checked in `latent_carry.py`'s self-check).

- `scratchpad/queue_latent1.sh`: RP=3 best.pt forked (a fresh optimiser), the same recipe as RP=3, 4 train-hours,
  hourly evals on sq 512, under the stall rule. B paused for it and resumes after (`scratchpad/handoff_latent1.sh`).
- **Step 0 is the parent re-read** (the carry is zero): DINO 6.41, CLIP 3.07, struct 0.639, held BCE 0.0581 (the
  parent's exactly). The same weights read 7.11 at 45852, so one seed's eval noise is again about 0.7.
- **Expected:** a DINO gain of 0.3 to 1.0 over the parent if the map's marginals are the limit, and the corners toward
  1.0, since tokens can say which links go together. A tie inside the noise is the most likely null.
- **Follow-ups.** A gain: a second seed, then settle:3 on the carry, and the carry becomes the deploy A. A tie:
  the hard-sample arm (a drawn draft carried instead). Worse: drop the carry. Memory is then not where A's layout
  tell lives, which points to region features and the plan.

### What latent1 measured (2026-11-22, stopped at 61 train-min)

Two evals without a best (seed 0: DINO 7.68 at 30 min, 7.75 at 60), so the stall rule's seed read ran: the parent
and latent1 at 60 min, seeds 100 and 200, both with today's B (`scratchpad/queue_seedlat1.sh`).

| seed | parent DINO / CLIP / struct | latent1 DINO / CLIP / struct | lone pixels, parent → latent1 |
|---|---|---|---|
| 0 | 6.41 / 3.07 / 0.639 | 7.75 / 3.33 / 0.699 | 0.051 → 0.062 |
| 100 | 7.14 / 3.16 / 0.663 | 7.83 / 3.41 / 0.659 | 0.055 → 0.065 |
| 200 | 6.87 / 2.93 / 0.647 | 7.71 / 3.14 / 0.673 | 0.057 → 0.067 |
| mean | **6.81 / 3.05 / 0.650** | 7.76 / 3.29 / 0.677 | real 0.055 |

- **The carry loses on every seed**, by 0.95 DINO on average, and it was dropped. The held BCE did not move (0.0581
  to 0.0583), so the plain loss cannot see what the carry changes.
- **It is the first arm that moves the L corners**: 0.80 to 0.88 (links) and 0.82 to 0.91 (pixels). Richer memory does
  carry the local shape. The price is lone pixels past real (0.065 against 0.055) and vertical stripes in the busy
  windows (the sheet), which the struct critic reads.
- The parent's step-0 re-read at today's B gave 6.41 against 7.11 at its own eval. The seed spread (6.41 to 7.14) is the
  noise, so a single-seed A read needs a second seed before it decides anything.
- **Conclusion.** Memory between A's passes is not where the image tell lives. The map as trained is the right
  carry. The next steps leave A's sampler alone: best-of-k scene plans, then the prior's colour count and value range.

## Where A's loss sits: lsplit1

A's held BCE moved 0.0582 to 0.0576 over 9 train-hours while DINO bounced 7.1 to 7.9.
`probes/palette/loss_split_read.py`
splits it on the 256 bench windows (RP=3 best.pt, its own first guess as the soft map, two hide seeds) by the real
link's
class: deep (a join inside a region), edge (a join with a pixel on a boundary), cut, small (a pixel in a region of at
most
4 px). Share of the total BCE:

| hidden | BCE | ECE | deep (36% of links) | edge (31%) | cut (22%) | small (10%) |
|---|---|---|---|---|---|---|
| 50% | 0.051 | 0.0008 | 0.002 | 0.395 | 0.161 | 0.442 |
| 90% | 0.288 | 0.0047 | 0.042 | 0.413 | 0.348 | 0.196 |
| 99% | 0.450 | 0.0048 | 0.101 | 0.340 | 0.399 | 0.161 |

- **A is calibrated at every hide rate** (ECE under 0.005), so it does not commit confident errors: early on it knows it
  does not know. Per-class calibration is not readable here, since the classes are set by the true value.
- **Early, the boundaries are a coin flip.** At 99% hidden a cut reads p(join) 0.49 and edges and cuts hold 74% of the
  loss. Where regions meet is drawn from broad marginals, one link at a time, and the plan is all A has.
- **The plan carries a little of the early layout.** With the plan's dropout token instead (`PLANDROP=1`) the BCE is
  0.519 / 0.309 / 0.0513 at 99 / 90 / 50% hidden against 0.450 / 0.288 / 0.0505. A link's prior entropy is 0.624
  nats, so at 99% the plan gives 0.069 of the 0.174 A knows, and 0.45 stays open. A 16 x 16 plan cannot place
  pixel boundaries; a finer plan moves the choice into the prior, it does not make the draw coherent.
- **Mid-draw, small regions are the cost**: 10% of the links, 44% of the loss at 50%.
- So the layout is set by independent draws from calibrated but broad marginals. What decides whether that is A's
  fault is whether later context can fix early choices: the revision read (`probes/palette/revise_read.py`, a rewind
  that re-hides committed links and redraws them among the rest, random or lowest-confidence; `queue_revise1.sh`) is
  queued with the chain read and best-of-k at B's 660-min pause.

next: [A drifts on its own draws](22-a-drifts-on-its-own-draws.md)
