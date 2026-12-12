# A to 840 minutes, draw order, the real-links oracle and the region fork (2026-11-20)

The setup is the same as [part 14](14-a-to-720-and-the-tells.md): stage A (`probes/palette/links_mdm5.py`, out
`scratchpad/links2c`), stage B frozen (`scratchpad/mdm4/stageB_30.pt`), 256 bench windows of whole 64 px scenes, with
A at 512 steps and B at 16.

## A at 780 and 840, then paused

| train-min | step | DINO FD | CLIP FD | struct AUC | held BCE 50% | DINO probe |
|---|---|---|---|---|---|---|
| 720 | 193027 | **12.875** | 4.956 | 0.658 | 0.0627 | 0.992 |
| 780 | 209120 | 14.775 | **4.923** | 0.660 | **0.0626** | 0.993 |
| 840 | 225231 | 14.160 | 5.152 | 0.669 | 0.0624 | 0.993 |

- At 780, CLIP FD and BCE set new bests.
- At 840, BCE moved by 0.0002, under the 0.0003 the rule needs, so no metric set a new best.
- A is not stalled. It has gone one eval without a best, and the rule needs 4.
- It was stopped at step 225307 to fork it (below) and resumes with `./gpu-job.sh links8e scratchpad/queue136d.sh`.
- The 840 weights are kept as `scratchpad/cpu_an/A840.pt`.

## The leak queue: the cut is not adopted

The 720 weights were read three more ways (`scratchpad/queue_leak.sh`). The link statistics come from
`link_errors.py` and the critics from `critic_tells.py`:

| read (720 weights) | DINO FD | CLIP FD | struct AUC | contradict | logistic / trees AUC |
|---|---|---|---|---|---|
| `draw_c`, seed 0 (part 14) | 12.875 | 4.956 | 0.658 | 0.140 | |
| `draw_c`, seed 100 (part 14) | 13.667 | 5.198 | 0.667 | | 0.682 / 0.753 |
| uncorrected (`CONSTRAINED=0`, no cut) | 28.337 | 8.537 | 0.978 | 0.140 | 0.981 / 0.983 |
| `draw_c` + leak cut 32, seed 0 | 13.502 | 4.898 | 0.662 | 0.085 | 0.672 / 0.737 |
| `draw_c` + leak cut 32, seed 100 | 13.745 | 4.901 | 0.666 | 0.092 | 0.695 / 0.804 |

- **The cut lost DINO on both seeds** (+0.63 and +0.08) while CLIP gained 0.06 and 0.30.
- It needed 1 DINO on both seeds to become a fixed step, so it stays off.
- It removes about a third of the contradictions without moving the critics. A count of contradictions is not the
  tell; the region sizes are: area in 256+ px regions is 0.430 drawn against 0.379 real.

## Does A know the link logic? (`probes/palette/connect_probe.py`)

On real held-out maps, a share of links is hidden and A's p(join) is read on hidden links whose regions are already
connected, or already separated by a known cut. On a real map the first kind is always a join and the second never:

| hidden | case | p(join) by distance (links in bin) |
|---|---|---|
| 50% | connected, path length 2 / 3-4 / 5-8 / 9-16 / 17-32 | 1.000 / 0.999 / 0.995 / 0.984 / 0.940 |
| 50% | separated, distance to the cut 0 / 1 / 2-3 / 4-7 | 0.001 / 0.003 / 0.038 (1089) / 0.126 (35) |
| 90% | separated, distance 0 / 1 / 2-3 | 0.004 / 0.006 / 0.013 |

- **On real context, A knows both rules.** It gets them right far more often than its draws suggest: 0.1% of
  separated links get p > 0.5.
- **It sees separation only near the cut.** p(join) rises from 0.001 at the cut to 0.13 at 4-7 links away, which is
  the reach that the region features hand it.
- **The draws contradict far more often than this.** The gap is either exposure (A reading its own drawn context) or
  amplification: one wrong join contradicts every known cut between the two regions it merges. The next probe should
  count distinct wrong joins, not contradicted cuts.

## Draw order is not the lever (`probes/palette/draw_order_probe.py`)

The probe uses the A840 weights at 512 steps on fixed windows: 32 windows at seed 0, 64 at seeds 1-3. The seed
changes only the order and the draw noise, so arms pair within a seed.

Schedules (cumulative share of links committed by step fraction u):
- linear: u
- ramp: 1 link a step, doubling every 8 steps
- cos: 1 − cos(πu/2)
- sig: 3u² − 2u³
- front: 1 − (1 − u)²

`:spread` defers a link so that no two links committed in one step lie within 1 px of each other.

| seed | linear | ramp | ramp:spread | other arms |
|---|---|---|---|---|
| 0 | 0.172 | 0.141 | | linear:spread 0.146, cos 0.169, sig 0.181, front 0.195, front:spread 0.173 |
| 1 | 0.164 | 0.125 | 0.158 | linear:spread 0.182, front 0.210, front:spread 0.194 |
| 2 | 0.192 | 0.176 | 0.131 | |
| 3 | 0.182 | 0.132 | 0.156 | |

The table gives contradict, the share of cuts whose ends a path of joins connects.

- **Ramp is better than linear:** −0.033 ± 0.015 (−19%), lower on all four seeds, paired t ≈ 4.6. It costs no draw
  time.
- **Spread is noise:** ramp:spread − ramp is +0.004 ± 0.043, and linear:spread's effect flips sign between seeds.
  Committing random links in the same step is fine.
- **Front-heavy is worse:** +0.023 and +0.046 over linear.
- **Where contradictions come from:** 72% are seen_merge (a join merges two regions a known cut separates), 27%
  seen_cut and 1% same_step. Nearly all arise in the last 128 steps.
- **Every arm under-segments:**
  - 107-145 regions a window against 173.6 real, and area in 256+ px regions 0.60-0.65 against 0.474 (64 windows);
  - that gap is 5-10x the largest difference between arms;
  - over 12 arm-seeds, contradictions track link share (r = −0.78), not regions or area (r = 0.22).
- **Decision:** evals keep linear, so A's history stays comparable. Ramp joins the end-of-recipe settings and is
  judged on A+B FD then. The fix belongs in A.

## The oracle: B causes the uncorrected collapse

The oracle runs B on the real links (`ORACLE=1`, `scratchpad/cpu_an/oracle/`, CPU):

| links → B | DINO FD | CLIP FD | struct AUC |
|---|---|---|---|
| real, `draw_c` | 7.146 | 2.546 | 0.590 |
| real, uncorrected, B 16 steps | 27.569 | 8.133 | 0.976 |
| real, uncorrected, B 64 steps | 21.079 | 5.402 | 0.950 |
| real, uncorrected, B 256 steps | stopped: region fill became part of B ([part 16](16-region-b-and-dither.md)) | | |
| A (720), `draw_c` | 13.502 | 4.898 | 0.662 |
| A (720), uncorrected | 28.337 | 8.537 | 0.978 |

1. **B causes the uncorrected failure.** Given perfect links, B alone reads 27.6 DINO, as bad as with A's links.
   B's sampler does not keep a region one colour, and `draw_c` mostly repairs B, not A.
2. **A's links cost about 6.4 DINO**, but only once the colours are corrected. Uncorrected, B's error hides A's.
3. **The 64-step read is a test of B committing many pixels per step without coordinating them:**
   - If 64 steps close most of the gap, more B steps or committing a region at a time is the fix.
   - If not, B needs a region-colour target: one colour per region as the output, which is what `draw_c` does from
     outside.
   - Either way, the B work (B fine-tuned on A's redraws) must be judged uncorrected, against this oracle row.
4. **64 steps close a third of the gap** (DINO 27.6 to 21.1, CLIP 8.1 to 5.4), and struct AUC stays at 0.95. The
   sheet has the right shapes, but each region is dithered with stray colours. More steps alone are not the fix, so B
   needs one colour per region as its target, or commits a region at a time. The 256-step read (45 min a 64-step
   run on the CPU, so about 3 hours) gives the curve's shape.

## The region-feature fork (owner-approved, running)

- **What it adds:** `probes/palette/links_reg.py` hands A connectivity facts computed from its known links at every
  forward:
  - per link: ends already connected, regions separated by a known cut, the size of the region a join would make;
  - per pixel: region size, extent and a random region id;
  - per window: the region count.
- **How it runs:** `links_mdm6.py` with `REGF=1`, `scratchpad/queue_rf.sh`, out `scratchpad/linksrf`. It forked from
  step 225307 with the new stem channels at zero.
- **Step 0 matches A:**
  - held BCE 0.0235 / 0.0624 / 0.3011, A's own 840 numbers;
  - suite: DINO 14.995, CLIP 5.243, struct 0.671 (A840: 14.160 / 5.152 / 0.669). The 0.84 DINO is draw noise, since
    the random ids consume random numbers, so take one read as ±0.8.
- **Cost:** 240 ms a step against 220 ms, and a 214 s link draw against 195 s.
- **Expected:** fewer seen_merge contradictions and more regions per window, with FD lower than A's own trajectory.
- **The evals** (link statistics from `link_errors.py` on each eval's dump):

  | fork min | step | DINO FD | CLIP FD | struct AUC | BCE 50% | contradict | regions/win | area 256+ | lone px |
  |---|---|---|---|---|---|---|---|---|---|
  | 0 (= A840) | 0 | 14.995 | 5.243 | 0.671 | 0.0624 | 0.163 | 134.7 | 0.580 | 0.0543 |
  | 30 | 7598 | 16.465 | 5.277 | **0.618** | **0.0595** | **0.037** | 166.5 | 0.424 | 0.0615 |
  | 60 | 15202 | 14.766 | **4.698** | 0.629 | **0.0590** | **0.020** | 148.8 | 0.434 | 0.0534 |
  | real | | | | | | 0 | 149.2 | 0.467 | 0.0550 |

  In 30 minutes contradictions fell 4x, which is more than A's whole run from 30 to 840 minutes (0.229 to 0.163),
  and struct AUC set a best for the chain. The segmentation swung from under to over: 12% more regions than real and
  12% more lone pixels, which likely costs the DINO. The optimiser was fresh at full LR, so the overshoot may settle.
  It did by 60 minutes: regions and lone pixels match the reals, contradictions are 8x below A840's, CLIP FD set
  the chain's best (4.698) and stat_gap fell from 0.297 to 0.108. The sheet's draws hold their objects (crow, moon,
  house, boat).
- **If it is flat after 2 hours** (two seeds): the separation facts were not what A lacked. The next arm is training
  A on its own drawn context (rule 13 of [learnings](../../../learnings.md)).
