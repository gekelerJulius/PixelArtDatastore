# Does ANY's training match its samplers? (owner, 2026-11-15 10:05)

part 1 of [Coarse to fine, part 8: ANY against raster (2026-11-15 afternoon)](../8-any-vs-raster.md) · next: [Raster at
T 1.0, the copy-only rows, and queue50 (15:15)](02-raster-at-t-1-0-the-copy-only-rows-and-queue50-15.md)

ANY trains on one mask family: each row hides cells independently at a rate drawn from U(0, 1), and on half the rows
part of the hidden cells is shown soft. The loss is a mean over all hidden cells in the batch. Read against what the
samplers feed the model, three mismatches by construction:

| mismatch | samplers it touches | how big |
|---|---|---|
| a row's weight is its hidden count, so low rates barely train | gibbs (48 of 64 lattice passes hide <= 75%, the last ones 1/64; every sweep hides 1/64), remask (scores and redraws at 1/4), conf/eb (cosine: most commits late) | the sampler draws cells evenly over the rate, training weights them 2 x rate: 5x under at 0.1, 30x under at 1/64 |
| training hides an iid scatter, the lattice samplers a regular grid | gibbs, softlat, snap, remask (its quarters are a stride-2 grid) | unknown; an evenly spread context may be easier, not harder |
| softlat's extra passes and snap's after coverage show every cell soft | softlat, snap, snapn (soft from a uniform lean is out of range already) | 0.3% of training rows come within 10% of all-soft |

conf/eb hide what the model is least sure of, so their masks follow content, which iid training never does. MaskGIT
trains and samples this way, so this one is accepted. KEEP4 and LVL_T only change the draw, not the input.

**Built, off by default** (`scratchpad/l2_ar.py`; the running trainer has the old code, and the default eval masks are
checked identical to the old file):
- `ANY_W=1`: each row's loss is the mean over its hidden cells. This is MDLM's 1/t weighting, so training weights the
  rates evenly, as the samplers use them. A row counts as at least 64 cells (one lattice offset), so a row hiding two
  cells does not get a whole row's weight.
- `ANY_LAT=p`: a share p of rows hides the lattice offsets from a random K onwards, in gibbs's order. On half of those
  the earlier offsets are soft. K = 64 is softlat's all-soft state, and K = 48 is remask's odd-odd quarter.
- `MASKS="..."`: held-out ce under named masks, then exit. The modes are `rate:R` (iid at R), `lat:K`, and `soft:F,tau`
  (all hidden, a share F soft, loss on the soft cells).

**The check** is the first step of gap48, about 3 min on the final ANY checkpoint. It compares lattice masks (lat:1, 4,
16, 48 and 63) with iid masks at the same rate, and all-soft with half-soft at tau 0.3 and 1.
- If lattice is at or below iid at the same rate, and all-soft at or below half-soft: the input states are read fine.
  Only the weighting is left, so the next ANY run (ANY L4, or the L2 continuation) takes `ANY_W=1`.
- If lattice or all-soft is worse by more than 2 SE: the next ANY run also takes `ANY_LAT=0.5`.
- Weighting cannot be read off this checkpoint, because low-rate ce is low by nature. It is decided by the next run's
  suite against this run's, on gibbs and remask.

## ANY L2's result, and what a tie says (2026-11-15 12:35)

**Final suite** (3.2 h on v2, warm from raster eval5, EMA, gibbs, T 0.95 like the yardstick; step 8,650):

| | held-out ce (ema) | stat_gap | DINO FD32 | sig_clusters | sig_hit | struct_auc |
|---|---|---|---|---|---|---|
| raster eval5 (v2, 1 h) | 0.8035 | 0.183 | 18.8 | 0.725 | 0.414 | 0.586 |
| raster v2, 5 h | 0.7714 | 0.198 | 17.2 | 0.800 | 0.367 | 0.556 |
| ANY, final | 0.977 (shuffled caption 0.979) | 0.213 | 19.7 | 0.775 | 0.406 | 0.611 |

ce is not comparable across orders (ANY predicts with any mask, raster with the past). On the suite, ANY trails raster's
5 h on four of five metrics and is inside the noise bounds above (clusters ±0.025, FD32 ±1.5) on most; gap48's seed
spread bounds the rest. ANY's own stat_gap went 0.104 -> 0.153 -> 0.213 across its last three evals while its ce fell
steadily, so one 128-draw set is too coarse for a stat_gap difference of 0.03.

**Probes** (`l2_tokcheck`-style token stats on 128 bench reals; real: run_x 3.56, run_y 3.31, lone 0.061, b=U 0.592,
slots/crop 24.5):

| arm | run_x | run_y | lone | b=U | parent kept | slots/crop |
|---|---|---|---|---|---|---|
| raster T 0.95 | 3.91 | 3.56 | 0.047 | 0.661 | 0.988 | 26.1 |
| raster T 1.0 | 3.40 | 3.15 | 0.075 | 0.594 | 0.983 | 28.1 |
| raster KEEP4 T 0.95 | 3.64 | 3.77 | 0.049 | 0.676 | 1.000 | 26.5 |
| ANY gibbs T 0.95 | 3.78 | 3.57 | 0.051 | 0.651 | 0.970 | 25.6 |
| ANY gibbs T 1.0 | 3.48 | 3.31 | 0.066 | 0.615 | 0.964 | 27.0 |
| ANY soft T 1.0 | 2.98 | 2.91 | 0.116 | 0.564 | 0.935 | 29.0 |
| ANY soft T 0.9 | 3.31 | 3.21 | 0.088 | 0.635 | 0.951 | 27.2 |
| ANY refine from real cells | 3.55 | 3.31 | 0.061 | 0.582 | 0.969 | 26.0 |

- ANY gibbs at T 1.0 is the closest arm to the reals' run lengths and lone pixels, closer than raster at either T.
  These are first-order stats; the suite's critics did not see it as a win.
- ANY contradicts its 4 px parent 3-4% of the time against raster's 1-2%; KEEP4 ends it for raster (1.000) and breaks
  raster's x/y balance (0.97 against the reals' 1.07), so forcing the parent costs something real.
- Soft is the worst arm, as expected: short runs and twice the lone pixels.
- Refining real cells keeps their stats (3.55 / 3.31 / 0.061): the model's fixed point sits on the data, so its gibbs
  chain does not drift away from reals. That is a precondition for remask to help, not evidence that it will.

**What the tie says.** ANY changed one thing, the order, and the gap stayed, so the gap sits in what both share.
1. Both-sides context was mostly redundant: L2 already reads the whole 4 px layout, which is the coarse context on
   every side. Before betting on context, ask whether the condition carries it.
2. Order seems to buy variety (clusters 0.775 against eval5's 0.725), the fixed-order rut it was meant to fix, not
   fidelity. Raster's own 5 h eval also reached 0.800, so this needs the seed spread before it counts.
3. ANY may be under-trained, not beaten: any-order models need several times an AR's compute for the same
   likelihood, and its training masks did not match its samplers (the mask check above). Either way it is not a cheap
   win, which the goal prefers.
4. The shared suspect with the clearest evidence is the condition: on v2, where nearly every row now has text, the
   shuffled caption still explains 0.25% for raster and 0.2% for ANY. More data alone gave ce 0.006 an hour and a flat
   suite (raster v2, above).
5. Process: the A/B ran before the suite's noise was known. gap48's seed spread comes first next time.

**Next, pending gap48:** L4 stays raster (the plan's tie branch). The next L2 run is raster on v2 with the scene's
SigLIP2 vector as a condition (`SIGC`, ported from `l4_ar.py`), forked from raster's v2 checkpoint, about 3 h ahead of
L4 SIGC's long run. Expect: held-out without the vector above with it by over 1% in the first hour, and sig_clusters /
sig_hit up first. If the vector explains under 1%, L2's bias path is too weak to carry any condition, and the fix is a
per-block condition, not more data.

**Built (12:45, not launched).**
- `L2_SIGC=1` in `scratchpad/l2_ar.new.py` adds a zero-initialised `Linear(1152, D)` of the scene's stored SigLIP2
  vector to L2's per-sample bias, dropped 10% in training. Its own env var, because `l4_ar.py` builds L2 as its judge
  from a checkpoint without the layer.
- A fork from a checkpoint without the layer keeps the trunk's Adam state (276 of 276 tensors; the layer joins as a
  second group), its step and its clock.
- Each eval adds "held-out without the vector". Draws take the "ret" arm, the stored scene nearest the caption
  (`L4.retrieve`), which is what L4 and a deployed draw would hand down; `SIGC_ARMS=ret,own,zero` adds the other two.
- CPU check passes with it off and on (a live vector, cfg's doubled batch), and the judge path loads
  `l4/l2_eval.pt` strictly.
- `scratchpad/queue49.sh` waits for L4 SIGC to start, stops it through its stop file, moves `l2_ar.new.py` into
  place, runs L2 SIGC for 3 h from `l2/last.pt` (10.33 h; TRAIN_S 48,000) into `scratchpad/l2sig`, then resumes L4
  SIGC. Launched after gap48 is read, unless gap48 changes the plan.

**The vector at deploy (owner, 12:55: "the real scene's SigLIP vector is kind of cheating").** At draw time it would
be, and the eval never judges on it: the judged arm is `ret`, the stored scene nearest the caption, which a deployed
draw has too. The problem was in training. Trained on its own vector, a scene learns that the vector names *this exact
image*, so at deploy, given a neighbour's vector, the model either copies that neighbour or meets an input it never
trained on. *Changed before launch*: each scene trains on a random one of its 16 nearest other scenes' vectors
(`scratchpad/l2_nb.py`, one ~5 min card pass in queue49, `l4d2/nb16.npy`), skipping any at cos >= 0.95 (copies,
recolours). This is IC-GAN's training (Casanova et al. 2021): the vector says what kind of scene, and a draw's
condition, retrieved or sampled from the reals, is the same kind of input as training's. The 10% drop stays. On a 20k
sample the nearest usable neighbour sits at cos 0.86 median.

The owner's two alternatives:
- *The caption's SigLIP2 text embedding*: L2 already has it (`pooled` -> `txt`, and the words by cross-attention). It
  is the condition that explains 0.25%, so adding it again changes nothing.
- *Masking part of the vector*: SigLIP2's dimensions are not separate attributes, so a random part masked is noise, not
  less information. The neighbour is the principled form of the same idea (it keeps the scene type and drops the
  instance), and Gaussian noise on the vector is the fallback if neighbours prove too close.

The first eval draws all three arms. Read: `ret` against `zero` is the honest gain; `own` against `ret` is how much a
draw would gain by being told the answer, and with neighbour training it should be small. A copy check (each `ret`
draw's distance to the retrieved scene against other reals) belongs in the rare tier before deploy.

### gap48's first half (13:05)

**The seed spread ran on the wrong checkpoint.** `gap48.sh` loaded `scratchpad/l2/eval5.pt`, a v1 checkpoint from
11-14 09:52 (held-out ce 1.0953). The yardstick is raster's 5th eval *on v2* (queue42 log line 60, ce 0.8035), which
was never saved under that name. The two seeds still measure draw noise for a fixed checkpoint:

| raster `l2/eval5.pt` (v1), T 0.95 | stat_gap | DINO FD32 | sig_clusters | sig_hit | struct_auc |
|---|---|---|---|---|---|
| seed 1000 | 0.293 | 31.2 | 0.625 | 0.281 | 0.694 |
| seed 2000 | 0.250 | 30.3 | 0.675 | 0.320 | 0.705 |
| spread | 0.043 | 0.9 | 0.050 | 0.039 | 0.011 |

Read as the noise bound until a better one lands: a sampler difference counts only beyond about **stat_gap ±0.04,
FD32 ±1, clusters ±0.05, sig_hit ±0.04, struct ±0.01**. Clusters' spread is twice the ±0.025 assumed earlier, so
raster 5 h's 0.800 against ANY's 0.775 is no difference at all. Two seeds give a loose spread, so queue49 now opens
with raster `l2/last.pt` (v2, 10.33 h) at T 1.0 on seeds 0, 1000 and 2000 (~11 min). That run also gives the raster arm
at the temperature gap48's ANY samplers draw at.

**Mask check → `ANY_LAT=0.5`** (rule at 10:05; `a` is the error rate, +- its SE):

| lattice | iid, same rate | gap (a) | in SE |
|---|---|---|---|
| lat:1 0.5508 | rate 0.984 0.5290 | +0.022 | 2.1 |
| lat:4 0.5094 | rate 0.9375 0.4710 | +0.038 | 3.7 |
| lat:16 0.4160 | rate 0.75 0.3814 | +0.035 | 3.1 |
| lat:48 0.2684 | rate 0.25 0.2721 | -0.004 | -0.3 |
| lat:63 0.2596 | rate 1/64 0.2448 | +0.015 | 1.3 |

The lattice shapes gibbs walks through first, from 1 to 16 offsets shown, are read worse than an iid scatter at the
same rate, by up to 3.7 SE. Evenly spread context ought to be easier, so this reads as a training mismatch, not a
harder task. Soft is fine: all-soft against half-soft is within 1 SE at both taus (1.7364 / 1.7282 at 0.3,
1.7328 / 1.7262 at 1). **The next ANY run takes `ANY_W=1 ANY_LAT=0.5`.** That also changes what a tie says: the
samplers that start on the lattice (gibbs, softlat, snap) drew from states ANY was weakest on.

**The last probes** (token stats, T 1.0; real 3.56 / 3.31 / lone 0.061 / parent kept 1.000):

| arm | run_x | run_y | lone | parent kept |
|---|---|---|---|---|
| hybrid | 3.02 | 2.93 | 0.102 | 0.954 |
| softlat | 3.34 | 3.21 | 0.075 | 0.961 |
| snap | 3.68 | 3.53 | 0.060 | 0.968 |

Starting from soft, hybrid is as fragmented as soft (lone 0.10 to 0.12). softlat sits with raster at T 1.0. snap
is nearest the reals on lone cells (0.060 against 0.061), with runs 3% to 7% long, and 62% of its cells had snapped
before the commit. On the suite, softlat (T 1.0) reads stat_gap 0.133, FD32 22.4, clusters 0.725, sig_hit 0.422 and
struct 0.698. Its stat_gap is the best any L2 has shown, but its FD32 is worse than gibbs at T 0.95. It is read
against gibbs at T 1.0 when that arm lands.

### gap48's samplers, and the call (14:15)

ANY's final checkpoint, T 1.0, seed 0, 128 draws on real 4 px layouts. Seed noise (above) is stat_gap ±0.04, FD32 ±1,
clusters ±0.05, sig_hit ±0.04, struct ±0.01.

| sampler | stat_gap | FD32 | clusters | sig_hit | struct | draw |
|---|---|---|---|---|---|---|
| gibbs | 0.099 | 21.0 | 0.750 | 0.398 | 0.679 | 336 s |
| gibbs KEEP4 | 0.118 | 22.0 | 0.775 | 0.398 | 0.663 | 337 s |
| gibbs LVL_T 1.2..0.9 | 0.204 | 22.2 | 0.750 | 0.406 | 0.708 | 342 s |
| snap | 0.105 | 22.1 | 0.775 | 0.398 | 0.687 | 351 s |
| snapn | 0.213 | 23.2 | 0.725 | 0.422 | 0.770 | 358 s |
| softlat | 0.133 | 22.4 | 0.725 | 0.422 | 0.698 | 356 s |
| soft | 0.433 | 27.1 | 0.700 | 0.359 | 0.907 | 275 s |
| remask R=16 | 0.158 | 19.4 | **0.850** | 0.430 | 0.712 | 332 s |
| remask R=16 KEEP4 | 0.134 | 19.7 | **0.850** | 0.391 | 0.714 | 333 s |
| conf (MaskGIT) | 0.230 | **18.1** | 0.775 | **0.484** | **0.654** | **117 s** |
| eb | 0.171 | 27.6 | 0.650 | 0.375 | 0.720 | 121 s |
| *raster v2 5 h, T 0.95* | *0.198* | *17.2* | *0.800* | *0.367* | *0.556* | |

- **Gibbs, snap, softlat and KEEP4 are one result.** Every pair is inside the spread on most metrics. The owner's
  snap and softlat do not beat plain gibbs. snapn, LVL_T and soft are worse.
- **remask buys variety, beyond noise**: clusters 0.85 against gibbs's 0.75 and raster's 0.80, and FD32 1.6 better, at
  gibbs's cost. With KEEP4 its stat_gap is back inside gibbs's spread, so remask + KEEP4 is ANY's best full-cost arm.
- **conf is best at a third of the cost**: FD32 18.1 (3 below gibbs), sig_hit 0.484 (+0.09), struct 0.654, all
  beyond noise. Only its stat_gap is worse (0.230, `run_px`). That fits MaskGIT's flat-first commits, which give
  runs too long. It is the cheapest sampler within spread of the best on the feature metrics. eb, the other cheap
  arm, is the worst but soft.
- **The gibbs cost curve** (token stats only) is flat: 64 passes with no sweep, 16 passes, and 16 or 64 with one or
  two sweeps all read run_x 3.44-3.48, lone 0.065-0.067, parent kept 0.963-0.964. 16 passes are enough, so gibbs can be
  4x cheaper with no loss that the probe can see. A suite at 16 passes would confirm it.

**The call: a tie, so L4 stays raster** (plan, status-2026-11-15.md). No ANY arm beats raster 5 h on FD32 or struct.
remask wins on clusters, conf on sig_hit, and each loses elsewhere by more than the noise. Raster's own T 1.0 arm
lands first in queue49; it could still move this, since temperature alone moved ANY gibbs's stat_gap from 0.213 to
0.099. ANY is not dropped. The mask check says it trained on the wrong states, and conf and remask show it holds
quality the raster order cannot reach. A second ANY run (`ANY_W=1 ANY_LAT=0.5`, conf and remask+KEEP4 as its
evaluated samplers) goes on the queue behind the condition work, not ahead of it.

**L4 condition probe (partial, 14:13).** With the scene's *own* vector, the vector explains 0.47% of held-out ce and
the caption 0.39%. Retrieved vectors sit at cos 0.804 to the bench real's own, against 0.719 for a random real. L4
reads its conditions about as little as L2 does, which is the reason the condition work goes next.

**queue49 launched 14:15** (`logs/pad-job-queue49.log`, its own scope; queue48f untouched). It waits for L4 SIGC's
first training step after the condition probe, then stops it with `stop_run.sh scratchpad/l4s2 pad-job-queue48.scope`.
After that: raster v2 seed spread at T 1.0 (~11 min), the neighbour table (~5 min), L2 SIGC forked from `l2/last.pt`,
and L4 SIGC resumed from `l4s2/last.pt`.
