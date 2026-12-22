# What could still stop L2 learning the data (review, 2026-11-15)

part 1 of [Coarse to fine, part 7: Review of L2, and the samplers (2026-11-15 morning)](../7-l2-review-and-samplers.md)
· next: [Soft rounds, gibbs, and diffusion (2026-11-15)](02-soft-rounds-gibbs-and-diffusion-2026-11-15.md)

The owner asked for this review before the run on data v2, so that structural fixes go in before the scaled run.

**Where it stands.** The stages are scored in isolation, on the bench's 128 reals at 128 px:

| arm | stat_gap | dino_fd32 | sig_hit |
|---|---|---|---|
| real 2 px cells -> G9 | 0.057 | 1.5 | 0.883 |
| real 4 px layouts -> L2 (T 0.95) -> G9 | 0.177 | 18.6 | 0.414 |

The first row sits at the floor, so G9 and the fill are not the gap. L2 is: from real layouts its critics read
0.59-0.75. **Its training state**: 17,350 steps and 4.24 h of train time. That is about 1.9 passes over v1. Held-out
ce went 0.914 -> 0.878 -> 0.849 -> 0.823 and is still falling steeply. queue46 resumes it on v2 when the data build
ends (about 02:05).

**The probe** (`scratchpad/l2_probe.py`, on the card, 85 s a temperature). L2 draws from each real's own 4 px map,
captionless, and is scored on the same 64x64 cells as the real 2 px cells. Run lengths are counted along x and along
y. "lone" is a cell with no same-slot 4-neighbour. "parent kept" means the drawn cells give back the 4 px map:

| | run_x | run_y | x/y | lone | b=U | parent kept | slots/crop |
|---|---|---|---|---|---|---|---|
| real | 3.56 | 3.31 | 1.07 | 0.061 | 0.592 | 1.000 | 24.5 |
| T 1.0 | 3.28 | 2.95 | 1.11 | 0.083 | 0.553 | 0.957 | 28.6 |
| T 0.95 | 3.90 | 3.43 | 1.14 | 0.050 | 0.637 | 0.969 | 26.3 |
| T 0.85 | 4.68 | 3.91 | 1.19 | 0.021 | 0.724 | 0.978 | 23.3 |

**1. Temperature is one knob where the data needs two, and no setting matches.** At T 1.0 the draws carry 36% more
lone cells than reals, with runs 8% short. At T 0.95 they carry 18% fewer lone cells, with runs 10% long. One knob
moves runs and speckle together, so the miss is in the conditionals themselves, not in the sampler. That is what an
underfit model looks like. *Fix*: data v2 (queued). Expect lone and run_x to bracket the reals at a single T once
held-out ce is under ~0.78. If they still cannot, the model's flat-area and edge cells need separate calibration.

**2. Raster order costs a measurable but small anisotropy.** Reals sit at x/y 1.07 and the draws at 1.11-1.19. The
excess grows as temperature falls, which is the copy-left error compounding along a row. At T 0.95 it is about 6% of
run_x. The streaks on `l2/sheet5.png` are therefore mostly temperature and underfit, with raster adding a bias on top.
It is not the main flaw on these numbers. Order still matters for the owner's other point, though: a raster cell sees
its right and lower neighbours only through the 4 px parent. So an outline pixel cannot be placed with the next row in
view. See the design discussion below.

**3. L2 contradicts its parent in 2-4% of 4 px blocks** (0.957-0.978 kept, real 1.000). The parent is a soft input,
so the drawn 2 px cells sometimes vote a different 4 px slot than L4 chose. That changes L4's layout after the fact.
*Fix*: a constraint at draw time, as follows. When the last cell of a 2x2 block is drawn, mask the slots that would
change the block's argmax. This takes about ten lines in `sample`. It needs no retrain, and it is exact for
raster order. *Built*: `KEEP4=1` in `l2_ar.py`, off by default, so queue46's run is unchanged. A slot is allowed
only while the parent can still win the block once the block's remaining inside cells are drawn: this is blocks4's
argmax, with ties going to the lower slot. Blocks cut by the crop's edge are left free. `scratchpad/test_keep4.py`
draws 8x8-cell crops at odd and even offsets with part of the scene outside them: 0 of 67 whole blocks lost their
parent, and with the flag off the same check fails. It goes into the next probe and eval once the card is free.

**4. The hand-off from 4 px to 2 px drops 21.4% of pixels.** That is the share whose slot is not their 4x4 block's
majority, and 56.7% of blocks hold more than one slot. Thin lines, outlines and text live in that share, and L2 has to
invent all of it with no location hint. This is most of what the real4 row above loses against real2. *Fix*: this is
L2's job by design, so it needs capacity and data (point 1) rather than a change. The structural alternative is for L4
to carry the same pair token as L2 (commonest slot plus the second). That moves part of the invention to a stage that
sees the whole scene. It would be a retrain of L4, so it is recorded here and not done.

**5. Train on real layouts, draw on drawn ones.** L2 only ever saw real 4 px maps. Deployed, it reads L4's draws,
which are smoother and drift (see the variety section). *Fix*: cascaded conditioning augmentation (Ho et al. 2021).
Corrupt t4 in training by resampling a random 5-15% of blocks from the neighbouring slots. Do it behind a flag in
the next run.

**How far is "far enough" for parallel drawing** (`scratchpad/l2_dist.py`, CPU, 128 reals). Take the event "a cell
leaves its parent's slot" (15.9% of cells). For each offset, measure the within-image correlation of that event
between two cells (phi). Also measure the excess same-slot rate when both cells leave, over the image's random-pair
rate. Both are averaged per image, so a busy scene's overall detail does not count as coupling:

| offset (cells) | 1 | 2 | 4 | 8 | 12 | 16 | 24 |
|---|---|---|---|---|---|---|---|
| phi, x | 0.260 | 0.234 | 0.180 | 0.135 | 0.109 | 0.092 | 0.066 |
| phi, y | 0.184 | 0.182 | 0.136 | 0.098 | 0.073 | 0.057 | 0.037 |
| phi, diagonal | 0.088 | 0.113 | 0.079 | 0.050 | 0.028 | 0.012 | -0.006 |
| same slot, x | 0.522 | 0.373 | 0.312 | 0.244 | 0.222 | 0.192 | 0.156 |
| same slot, diagonal | 0.240 | 0.176 | 0.127 | 0.071 | 0.046 | 0.018 | 0.001 |

Along a diagonal, coupling is gone by 16 cells (32 px). Along the axes it is still there at 24 cells. That is long
straight structure: horizons, floors, wires and walls. These figures are unconditional, though. What matters for
parallel drawing is the coupling left *after* the parent and the cells already drawn, and only a model can measure
that. A stride-8 lattice, i.e. 64 rounds of 64 cells each with every round seeing the earlier ones, leaves its
same-round cells 8 cells apart. There the unconditional coupling is phi 0.05-0.14.

**Design discussion with the owner (2026-11-15).** The owner's point: drawing everything in parallel already failed.
G10l, the flow model with CONF, was that attempt (struct 0.87). The reason is that one committed pixel tells its
neighbours where an outline runs. Their proposal is several rounds over random or far-apart subsets, each nudging
cells towards a decision without locking it in, so the others can adjust. The version that keeps G10l's lesson is to
make the decisions hard but revisable:

- train one bidirectional model on random subsets of known cells (any-subset; the transformer is unchanged, the mask
  is not causal);
- draw a first pass in lattice order, coarse to fine;
- then run Gibbs rounds, which re-draw a random subset of far-apart cells given all the others, with the temperature
  falling round by round.

Precedents are BERT as a Markov random field (Wang & Cho 2019), predictor-corrector sampling for discrete diffusion
(Campbell et al. 2022) and ReMDM (2025). The risks are slow mixing for coupled structures and inconsistent
conditionals. The check for the second is to run refinement rounds starting from real grids: the stats must stay at
the floor.

**Decision (made without asking, reversible).** queue46 still resumes the raster L2 on v2. The probe says raster
order is not the main loss, and every step on v2 carries over: the any-subset model is the same network with a
different mask, warm-started from those weights. The any-subset model is built behind a flag and tested with this
probe on real layouts. Its yardstick is the real4 row: x/y within 0.03 of the reals, parent kept at 1.0, and
stat_gap and dino_fd32 below the raster model's at equal train time. It replaces the raster run only if it wins.

**Done without asking.** The L4 SIGC filler was paused from 23:40 to 00:30 for the card probe. It saved at step
46,400 and resumed through `scratchpad/queue44b.sh` under the same scope name, so queue46's `stop_run` still finds
it.

**The full suite's floor** (`probes/gen_metrics.py --full`, CPU, 2026-11-15). It compares the bench's 128 reals
with 128 other reals:

- stat_gap 0.114, named_auc 0.451, cooc_tv 0.165, dino_fd32 7.91;
- sig_clusters 1.050;
- dino_auc 0.523 [0.451, 0.593], siglip_auc 0.496 [0.432, 0.563], pixel_auc 0.456 [0.378, 0.530];
- precision 0.836, recall 0.828, density 1.098, coverage 0.984.

**run_px is the worst stat even between two real sets.** So "run_px is the worst stat" on a draw set says nothing
unless its gap is above this floor. That is one more reason the probe's run-length table, not the suite's worst_stat,
is the evidence on streaks.

The critic AUCs' intervals at 128 against 128 are about ±0.07 wide. So a draw set is indistinguishable on this bench
when its AUC is below about 0.59. Telling smaller gaps apart needs more draws.

**The owner's soft variant, and the queue reordered (2026-11-15 01:00).** The owner asked whether soft values pushed to
commit a little more each round could beat hard revisable choices. Pressure alone cannot work: it repeats G10l. A cell
that is 50/50 between two outline positions shows its neighbours the average, and sharpening everything in parallel
from there makes double lines or gaps. The fix is noise in each round: each cell's lean is a Gumbel-softmax sample of
the model's prediction, and its temperature falls to a commit. Hard Gibbs is the same thing with the temperature at 0.

Both run on one model, `ANY=1` in `l2_ar.py`:

- **Inputs.** A cell is shown hard, hidden or soft. A soft cell's input is its a as the model's own hidden-pass
  prediction, Gumbel-sharpened at tau ~ U(0.05, 1), with its b hidden. That is self-conditioning, so training sees what
  the soft sampler feeds it.
- **Loss and attention.** The loss is on the hidden and soft cells, and attention is bidirectional.
- **`SAMPLER=gibbs`.** A stride-8 lattice pass, coarse to fine, then SWEEPS sweeps that redraw far-apart subsets with
  the temperature annealed.
- **`SAMPLER=soft`.** ROUNDS rounds in which every a is re-sharpened from tau 1 down to 0.05, then committed, then b is
  drawn on the lattice.
- **`init=`.** Gibbs starts from given cells. This is the consistency check from real grids.
- **The check.** `scratchpad/test_l2any.py` checks that both samplers draw valid cells, that the lattice covers every
  cell once, that attention reaches backwards, that the loss sits on hidden cells only, and that the new parameter
  trains. The raster `check()` still passes.
- **Where the code lives.** The code sits in `l2_ar.new.py` until queue46's L2 has imported the old file; queue48
  then swaps it in and keeps the old one as `l2_ar.raster.py`.

queue48 replaces queue43, which is stopped. queue43 would have handed the card to L4 for 72 h after 6.5 h of L2, and it
warm-started L4 from l4c, which threw away the filler's 3 h of SIGC. The order now:

1. L2 raster on v2 (queue46), from the end of the data build.
2. At 3.3 h, a copy of the checkpoint, `l2/fork.pt`.
3. At 6.7 h, raster stops.
4. ANY from the fork, for exactly the train time raster had after it (from the checkpoints' `t`). This is a fair
   head-to-head from the same weights.
5. The probe:
   - raster at T 0.95 and 1.0, and with KEEP4;
   - ANY gibbs at T 0.95 and 1.0;
   - ANY soft at T 1.0 and 0.9;
   - ANY gibbs refining real cells for 2 sweeps.
6. L4 SIGC on v2, resumed from `l4s1/last.pt`.

*Expect*: on the probe, ANY gibbs brings x/y within 0.03 of the reals' 1.07 and the lone rate near 0.061 at a single
T. Refining real cells must leave the stats at the reals'; if it drifts, the conditionals are inconsistent and the
sweeps are the cause. Soft is the long shot: it matches gibbs only if the self-conditioned inputs are close enough to
its rounds.

*Next steps*:

- If ANY wins on the probe and on real4's critics, L2 continues as ANY.
- If it ties, raster continues, because it is cheaper to draw: gibbs at stride 8 is 128 full passes against raster's
  4,096 cached steps, about 5 min against 85 s for 128 crops.
- If it loses, the measurement says why: the refine run separates bad conditionals from bad ordering.

The fair SIGC eval arms have to go into `l4_ar.py` before step 6, about 13:00.

**Two failed starts, and the restart (2026-11-15 01:35).** L2 on v2 died at its first held-out eval: `KeyError` in
`g10e_flow.Cached.enc`. `l4_parts2.py` gave every v2 row a caption and rebuilt v1's under the florence2 rule, but the
text cache (`g10e/tcache`) holds only the windows v1's old parts composed. That is 590k windows in 32 GB, so v2's
would be about 550 GB, which does not fit. `Cached.enc` now runs SigLIP2's text tower live on the windows it lacks, the
same call `cache()` makes. Checks: on cached keys the live result matches the cache at pooled cos 0.99997 (words
differ only by bf16 rounding). The training rate is unchanged: 1.1 steps/s, as on v1. The tower runs on the loader
threads, about 120 ms for 16 rows.

The second start trained zero steps. queue46's `stop_run.sh scratchpad/l2 pad-job-queue41.scope` was written when
queue41 was L2. queue41 had since become the L4 filler, which writes to `l4s1`, so the stop file landed on the L2 run
that queue46 started next. Nothing was lost: the run saved at step 17,400 and exited.

`queue46b.sh` and `queue48b.sh` replace the two scripts. They are the same plan without the stop and without the
data-build wait, and queue48b's clock started at 01:30. The swap had already happened, so the raster run now trains
through the ANY file with ANY off. Its raster path is the one `check()` covers, and the parameter `msk` exists only
under ANY, so old raster checkpoints still load strictly.

**The fair SIGC arms are in (`l4_ar.py`, for step 6).** `retrieve()` gives each bench caption the stored scene vector
nearest its SigLIP2 text vector, out of all 2.55M. It never picks the bench real itself (by id), a copy of it (cos
above 0.95 to its crop's own vector), or a row without a vector. A CPU check on planted copies passes.

`SIGC_ARMS` (default `ret`) names the arm that judges `best.pt`. The first eval of a run draws all three arms once:
`ret`, `own` (the old upper bound) and `zero`. Their gap measures how much of the SIGC gains was the draw reading back
its own condition. Later evals draw the judged arm only, so the draw budget stays at its 10%. A checkpoint judged on
another arm resets `best`; l4s1's 14.51 was judged on `own`.

*Expect*: `ret` sits between `zero` and `own` on sig_hit and clip_fd32. If `ret` is no better than `zero`, the vector
path only helps when it is told the answer. Then the deployed L4 needs a prior over vectors, conditioned on the
caption, rather than retrieval.

**L2 on v2, first eval (02:35, 1 h in, step ~21,000).** EMA held-out ce 0.8035 (v1's best weights were at 0.823). The
shuffled caption still explains only 0.3%. From real 4 px layouts: struct_auc 0.586, stat_gap 0.183, dino_fd32 18.8,
sig_hit 0.414, sig_clusters 0.725. That is level with the starting weights (struct 0.587), where v1 had drifted
0.610 -> 0.751 over the same kind of hours. One eval is inside critic noise, so the drift question needs the next two.

**L2 on v2, three evals (to 04:45).** From real 4 px layouts:

| eval | held-out ce (EMA) | struct_auc | stat_gap | dino_fd32 | sig_hit | sig_clusters |
|---|---|---|---|---|---|---|
| 1 h | 0.8035 | 0.586 | 0.183 | 18.8 | 0.414 | 0.725 |
| 2 h | 0.7933 | 0.560 | 0.152 | 18.2 | 0.367 | 0.725 |
| 3 h | 0.7845 | 0.606 | 0.267 | 18.1 | 0.359 | 0.700 |

Held-out ce falls 0.010 an hour, and dino_fd32 creeps down. The critics are not monotone, unlike v1's
0.610 -> 0.751, so for now v2 has stopped the drift. Read against noise: run_px is the worst statistic even real
against real (floor stat_gap 0.114), and one 128-draw set moves struct by a few hundredths. The shuffled caption
still explains 0.27%, so the caption is not read on v2 either. best.pt is the 2 h one (struct 0.560).

**L2 on v2, evals 4 and 5 (to 07:00).**

| eval | held-out ce (EMA) | struct_auc | stat_gap | dino_fd32 | sig_hit | sig_clusters |
|---|---|---|---|---|---|---|
| 4 h | 0.7772 | 0.605 | 0.244 | 16.9 | 0.398 | 0.750 |
| 5 h | 0.7714 | 0.556 | 0.198 | 17.2 | 0.367 | 0.800 |

The loss still falls about 0.006 an hour. struct moves back and forth inside its noise (0.556-0.606), and cluster
coverage reaches 0.800, its best. The run has not drifted. The shuffled caption is still within 0.25%.
