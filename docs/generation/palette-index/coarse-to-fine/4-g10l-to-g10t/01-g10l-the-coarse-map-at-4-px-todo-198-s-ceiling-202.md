# G10l: the coarse map at 4 px (todo/198's ceiling), 2026-11-13

part 1 of [Coarse to fine, part 4: G10l to G10t: structure, PG and the sampler's own states
(2026-11-13)](../4-g10l-to-g10t.md) · next: [G10o: the advantage scaled by the batch, not the group
(queue22)](02-g10o-the-advantage-scaled-by-the-batch-not-the-gro.md)

G10k stopped (owner) at step 55.5k, 345 min, 12 evals: held-out EMA loss fell 0.794 -> 0.772, but no steady gain over
G10j - raw named_auc swung 0.60-0.90 (best 0.595 at 40.4k, then 0.833), EMA named_auc 0.72-0.96 (G10j EMA 0.779). The
structure metrics on the reals' own mode maps say how much
layout each block size can hand down: mid-size shapes 0.187 real, 0.177 at 4 px, 0.133 at 8 px, 0.000 at 16 px
(`scratchpad/coarse_scales.py`, 32 windows). G10j's 16 px map gave it nothing below a scene region. G10l is G10j with
`CPX=4` (`scratchpad/queue19.sh`, warm from `g10j/last.pt`; the coarse channels are the same four, so it loads
whole). The bench hands G10 the real map, so its suite is the ceiling of a 4 px layout stage.

* **Expect:** structure AUC well under 0.919 and mid near the reals by the second eval; stroke up, since the thin
  lines now sit inside parts that are given; named_auc under G10j's 0.652 raw.
* **If it holds:** build the 4 px layout model (a G10-shaped flow over 64x64 cells, the 16 px map as its own coarse
  input) and measure G10l on drawn maps.
* **If stroke stays near 0.05 with the parts given:** thin lines are the fine model's own gap at any layout, and the
  next lever is a structure term in its loss.

**G10l's first eval (EMA, step ~4.8k):** suite raw named_auc 0.632, FD32 23.3 (G10j 0.652 / 31.1); EMA 0.783 / 24.3.
Read as a reconstruction, not a draw: the bench hands G10l the real 4 px map of the same 128 scenes the suite scores
it against, and the map alone settles most of each window. On the bench reals, a 2 px cell's a is its block's mode
for **0.838** of cells at 4 px blocks, 0.755 at 8 px, 0.672 at 16 px (`scratchpad/coarse_leak.py`; 15% of 4 px
blocks are ties, which argmax breaks to the lowest slot id). G10l's t-bins agree: from pure noise its a is wrong for
0.25 of cells. FD32 falling 31 -> 23 is mostly the map; named_auc barely moving with 84% of cells given is the signal -
the cells G10 draws itself are still a tell. A 4 px layout model would have to draw a 64x64 index map with the
parts in it, which is G10j's problem at half the size, so the cascade moves the hard part rather than shrinking it.

### The repeat-or-detail decision: options (owner discussion, 2026-11-13)

Pixel art is long same-colour runs broken by rare single-pixel decisions (an outline pixel, an eye), and both
missing one and doubling one are tells (G10j: stroke 0.05 against the reals' 0.276; lone pixels 0.020 against
0.008). How G10 makes the decision now: per 2 px cell (commonest colour, plus uniform or a second colour), with
G9's hop placing the 1 px pattern inside mixed cells - the hop is clean on the real 2 px map (match 0.717, the
reals' stats), so the failing decision is "mixed or not, and with what" at 2 px. The trunk attends globally over
tokens of 4x4 cells (8x8 px); one Linear writes a token's 16 cells from its 384-d vector, then a 2-layer conv; and
CONF commits the surest cells first on MaskGIT's cosine count, which commits the most cells per step at the end -
the least certain cells, which are the outlines and details, land last, hundreds a step, blind to each other.

Two things the evidence already says. A wider view alone does not give "exactly one": two neighbours each at 30%
"outline", drawn in parallel, come out zero or two about half the time; that needs decisions that see each other,
or training that grades the joint. G5 (pixel-at-a-time, each pixel seeing the ones drawn) got the named stats to
chance (C2ST 0.484) and failed only on its 15 px window. And size alone has not helped: G3e at 18.5M did worse
than 7.8M, G10k's loss fell while the critics stayed flat.

Options, cheapest first; all worth testing:

1. **Commit by confidence, not by count** (sampler only, CPU, the trained G10j). MaskGIT's concave count assumes
   early guesses are blind and late ones have context; here confidence ranking leaves the hardest cells for last
   and the flat ones are known early (coarse map given). Commit every cell above a confidence bar whenever it gets
   there, and cap the uncertain cells a step, so the last ones go few at a time and each reads its committed
   neighbours. Risk: committing early mistakes, which is why the bar, not a reversed count. CHECK (one 2x2 phase a
   step) was a null, which argues the per-cell distributions themselves matter too.
2. **Smaller patches** (retrain, trunk warm-starts with interpolated positions): tokens of 2x2 cells, 4096 tokens
   for 1024. DiT's patch ablation is its largest lever (/2 far over /8). The decision then sits in the attention
   with the global view, not in the out layer. About 4-8x a step.
3. **Hybrid draw: parallel for flat cells, sequential for hard ones.** The ~80% that copying gets right drawn in
   parallel as now; the uncertain ~20% one small group at a time with full view (G5's order, a global context) -
   ~3k steps over the hard cells, not 65k over every pixel. Needs training that shows a model mostly-committed
   windows (CLEAN at high shares).
4. **A critic in training** (todo/195): structure stats or a small pixel discriminator on whole drawn windows,
   fed back by policy gradient or straight-through, CE kept as anchor. It sees "two outlines where one belongs",
   which per-cell CE never does; it fixes the training side whatever the architecture.
5. **Dense pixel-level AR with a global view** (owner's idea): G5's causal convs plus attention to whole-scene
   coarse tokens (PixelSNAIL's shape). The most capable and slowest to draw (65k sequential pixels at 256); run as
   the test of whether the target is learnable at all, not the model to ship.

Also queued, on whether real palettes make draws repeat whole scenes (owner): (a) copy check - G10j's draws'
nearest training scene by DINO, against the reals' own nearest-neighbour similarity; (b) palette swap - the same
windows drawn in another real's palette, structure stats re-run. If (a) shows copying, a palette model (unique but
in-distribution, todo/192/194) moves up; if (b) leaves strokes and specks unchanged, the palette is not behind the
within-image repetition.

#### CONF off: the confidence ranking is what removes the strokes (2026-11-13)

G10j best.pt, 32 bench windows on the CPU, `probes/structure.py`, in the same draw with only CONF toggled
(`scratchpad/g10_dump.py`, `scratchpad/g10j_noconf.out`):

| draw | stroke | dot | tiny | mid | structure AUC |
|---|---|---|---|---|---|
| real | 0.276 | 0.008 | 0.010 | 0.182 | real-real control 0.605 |
| CONF on (bench) | 0.045 | 0.014 | - | 0.079 | 0.919 |
| CONF off (random order) | 0.153 | 0.034 | 0.049 | 0.126 | 0.876 |

Turning the ranking off triples the strokes and lifts the mid-size regions, so the model *can* draw lines: the
confidence order was leaving them for the last big batches, where they were decided together and dissolved. It
also doubles the stray dots, because a random order commits unsure cells early and alone. The two failures are
the two sides of the per-cell decision: neither order gives the reals' strokes without specks. `CBAR` (option 1,
a flag in `scratchpad/g10e_flow.py`: every cell with p >= CBAR commits at once) is the next check. If it keeps
CONF's low dots *and* raises the strokes, it goes into the bench. If it falls between the two rows, the order is
not the lever and the per-cell distributions are (options 2-4).

**CBAR=0.95: worse, the opposite of the expectation** (`scratchpad/g10j_cbar.out`, same 32 windows):
stroke 0.018, dot 0.006, edge 0.068, big 0.883, detail 0.113, structure AUC **0.978** (CONF 0.919, random 0.876).
Committing every sure cell at once commits the flat background in the first steps, and every later cell then
reads a window that is mostly committed flat colour and continues it. The dots go (0.006, below the reals' 0.008)
with everything else that is small. So the order is a dial between specks and flatness, and no setting of it
reaches the reals: the more context a cell sees before it is decided, the more it repeats. That is the
mode-seeking failure in the model's conditionals themselves, not in the schedule. Option 1 is closed (CBAR stays
a flag, default off). The lever is what a cell's distribution is trained against, options 2-4 below.

### What could still stop G10l learning the data (review, 2026-11-13)

Ranked by expected value per hour. Cleared: the G9 hop (pixel match 0.717, stats at the reals'), CHECK (same-step
cells independent, as designed), train/bench consistency of the coarse map.

1. **The fine model's conditionals repeat their context.** Evidence: the three draw orders above - CONF 0.919,
   random 0.876, CBAR 0.978 structure AUC; strokes 0.045 / 0.153 / 0.018 against 0.276. Mechanism: per-cell CE
   is minimised by the marginal, and in pixel art the marginal of any cell next to a flat run is "the run", so
   the more context is committed the more a cell repeats; the rare outline pixel is a low-probability event that
   only a sampler at temperature 1 with little context picks, and then in the wrong place. Fix: train against a
   judge of the joint, not the marginal - todo/195's critic in training (option 4), or a sequential head for the
   hard cells (option 3). Cost: option 4 ~150 lines, warm start from g10j, ~4 h card.
2. **G10l's suite is circular and the cascade moves the problem.** Evidence: the 4 px map already decides 84% of
   cells (coarse_leak: 0.838), and the bench gives G10l the *real* map of the same 128 scenes it is scored on.
   named_auc barely moved with 84% given, so the fine model's own 16% are the tell. Fix: score G10l only on drawn
   maps (needs a coarse-map model), or VAR-style next-scale prediction (Tian et al. 2024) so every scale is drawn.
   Cost: a coarse model is the same trainer at L/2, ~3 h card.
3. **No conditioning augmentation on the coarse map.** A cascade trained on clean real maps meets drawn ones at
   test time (Ho et al. 2021). Fix: noise/corrupt the map in training. Cost: ~10 lines, only matters once #2's
   coarse model exists.
4. **Selection and eval noise.** Raw named_auc swings 0.60-0.90 between evals of the same run; best.pt is picked
   on held-out loss, which falls while the critics stay flat (G10k). Fix: put `probes/structure.py`'s AUC into
   the eval line and select best.pt on it. Cost: ~20 lines, no card.
5. Minor: coarse-map argmax ties (15% of 4 px blocks) break by slot index, a tiny systematic bias. Cost: 2 lines.

**Owner's answers (2026-11-13):**
* Point 1: build now. This is G10m, below.
* Point 2: later. The notes went into todo/198.
* Points 4 and 5: build. `SELECT=struct` picks best.pt by the EMA suite's structure AUC, and every suite line now
  prints `struct_auc`. `CTIE=1` breaks ties in the coarse map by a fixed random order. Both are off by default.

G10l was stopped at step 11.3k (72 min) to free the card. At its last eval it read: EMA suite named_auc 0.758,
FD32 18.6, stat_gap 0.400; finish named_auc 0.660, FD32 13.9; held-out EMA loss 0.5966.

### G10m: the critic in training (todo/195, queue20)

G10j's EMA plus `PG=1`. Each step trains on 24 rows of CE as before. On top of that it draws 4 training conditions
4 times each with the bench sampler (CONF, 50 steps). It then refits a pixel critic on the batch's real 2 px maps
against those 16 draws. Finally it applies a policy gradient to the draws' committed (a, b) picks:
* the reward is the critic's logit, z-scored within each condition's group of 4 (GRPO);
* 4 sampler steps are re-run with grad, chosen in proportion to the cells each step commits, weighted 1 / (K p);
* the term is a per-cell mean of log p, the same scale as the CE.

Judges kept out of the reward: DINO, SigLIP, the suite's pixel critic, and the structure stats. `scratchpad/
pg_check.py` (CPU) confirms the pieces: a recorded step re-run in train mode gives the draw's logits exactly, the
committed picks' log p is finite, and the term has a gradient. The step-0 line (`ema0`) is G10j's own score on this
eval.

**Expectation:**
* The critic separates real from drawn at well over 90% from the start.
* The within-condition spread of its verdicts is over 0.2 of the between-condition spread. Below that there is
  nothing to choose from (critic-training.md gate 2), and the `spread` field on each step line answers that gate.
* Structure AUC falls from about 0.92 towards 0.8 within the first two hours, strokes rise, lone cells approach the
  reals' (`lone` against `lone_real`), and DINO's named_auc follows rather than holds.

**Next steps by outcome:**
* Structure and DINO both fall: keep training. Then add a SigLIP-patch critic to the reward, with DINO still held
  out.
* The critic's verdicts move but the judges hold: the critic is being gamed (critic-training.md's hacking risk).
  Try a frozen-critic arm against this refitted one, and a larger CE anchor.
* Spread under 0.2, or no change at all: the sampler's draws are too alike per condition. Raise CTEMP for the PG
  draws only, or switch to best-of-K distillation.

**Result (stopped at step 150, 11 min): the push speckled the draws.** The critic was never ahead. It recognised
reals 46-67% of the time and drawn maps 69-100%, so its verdicts were close to noise, and at PGW 1 that noise
outweighed the CE anchor. The spread gate passed (0.57-0.90), so there was something to choose from. What the push
chose was speckle:

| | G10j (ema0) | G10m raw, step 150 | G10m EMA, step 150 |
|---|---|---|---|
| lone cells (reals 0.04-0.06) | 0.044 | 0.17-0.21 | — |
| flow CE | 0.74 | 1.14 | — |
| suite struct_auc | 0.942 | 0.958 | 0.946 |
| suite named_auc | 0.792 | 0.837 | 0.793 |
| suite FD32 | 31.9 | 44.1 | 31.9 |
| held-out loss | 0.7948 | 0.8450 | 0.7945 |

The EMA had not moved yet; the raw weights had, the wrong way on every judge.

### G10n: the critic kept ahead (queue21)

G10m with four changes. The first is the owner's (2026-11-13): the critic's step count follows its accuracy. Before
its update it scores the fresh draws and the batch's reals, then takes 1 + 7 * min(1, 2 (1 - acc)) steps on them. That
is 8 at chance, 4 at 75% and 1 at 100%. The other three: the push is off while that accuracy is under 60%
(`PG_GATE`); PGW drops to 0.1; and the run stops itself, saving first, when the last 50 steps' lone cells pass 1.5
times the reals' (`PG_LONE`). Each step line now carries `cacc` (accuracy before the update) and `csteps`.

**Expectation:** `cacc` climbs past 0.6 within about 50 steps of 8 critic steps each, then settles at 0.7-0.85 with
2-5 steps. Lone cells stay under 0.07. The flow CE stays within 0.05 of G10j's. Structure AUC falls slowly from
0.942. At PGW 0.1 a fall of 0.02 in two hours would be a signal.

**Next steps by outcome:**
* Lone cells hold and structure falls: keep training. Raise PGW to 0.3 once the EMA judges agree.
* Lone cells hold and nothing moves: the push is too weak or the critic reads something the judges do not. Try
  PGW 0.3, then a frozen-critic arm.
* The speckle stop fires again with the critic ahead: the critic itself rewards speckle, so the pixel critic is
  the wrong reward. Use `lone` as a penalty, or move the critic to DINO/SigLIP patch features, keeping the other one
  as the held-out judge.
* `cacc` never reaches 0.6: the critic is too small for 2 px maps. Widen it (64 to 128 channels) before anything else.

**First leg (300 steps, 22 min).** The schedule kept the critic ahead. It ran at `cacc` 0.73-0.96 on 2-5 steps,
against G10m's 0.5-0.67 on one. The speckle stop then fired at step 300 (lone 0.112 over 50 steps against the reals'
0.046), and it was a false alarm. On the same 64 bench windows, drawn at 1 px after the hop
(`scratchpad/g10_dump.py`, `probes/structure.py`), the stopped raw weights have *fewer* dots than G10j:

| | real | G10j EMA | G10n raw, step 300 |
|---|---|---|---|
| dot | 0.0078 | 0.0171 | 0.0142 |
| tiny | 0.0103 | 0.0264 | 0.0206 |
| stroke | 0.276 | 0.046 | 0.092 |
| edge | 0.200 | 0.146 | 0.164 |
| structure AUC (real-real control 0.433) | | 0.913 | 0.886 |

The suite agreed: raw named_auc 0.664 (G10j 0.792), stat_gap 0.441 (0.593), FD32 30.7 (31.9); the EMA has not
moved yet (0.786). `lone` counts single 2 px cells on the PG draws' a-tokens. Per step it swings from 0.05 to 0.2 on
16 draws of 4 conditions, so it is a noisy proxy, not the judge. The run resumed with the backstop at 3x.
(The stop had also written the full TRAIN_S as the saved train time, which would have made a resume exit at once; it
now sets a separate flag.)

**Second leg: the speckle is real, and it is not the critic's choice.** The resume stopped again at step 350 (lone
0.158 against 0.044 over 50 steps). On the bench's own 2 px maps (`scratchpad/bench_lone.py`, 64 windows), stray
cells were real 0.054, G10j EMA 0.059, G10n EMA 0.059 and **G10n raw 0.193**. The raw suite agreed: struct_auc 0.959,
FD32 36.4. Then G10n's own critic scored the same 64 windows (`scratchpad/crit_pref.py`). Reals got a mean logit of
+8.2 (93.8% > 0), the clean EMA draws +0.2 (40.6%), and the speckled raw draws -1.2 (21.9%). It put raw above EMA on
only 21.9% of windows. So the critic already reads speckle as fake, and the push still made it. The likely
mechanism is GRPO's per-group std. The four draws of a condition were nearly alike (spread 0.18 at step 350), so
dividing by their own std blew noise up to +-1 advantages. A push that follows noise is a random walk, and a random
walk wears fine structure into speckle faster than the CE anchor restores it.
