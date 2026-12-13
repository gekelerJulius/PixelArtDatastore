# Coarse to fine, part 3: The restart to G10k: REG, PSAMPLE, CLEAN, CONF, BCOND, structure stats (2026-11-12 - 11-13), part 2

previous: [Coarse to fine, part 3: The restart to G10k: REG, PSAMPLE, CLEAN, CONF, BCOND, structure stats (2026-11-12 -
11-13)](01-coarse-to-fine-part-3-the-restart-to-g10k-reg-psam.md) · part 2 of [Coarse to fine, part 3: The restart to
G10k: REG, PSAMPLE, CLEAN, CONF, BCOND, structure stats (2026-11-12 - 11-13)](../3-restart-to-g10k.md)

- a-iso: a cell's main colour shared by none of its 4 neighbours. b-new: a mixed cell's second colour found in no
  neighbour.
- The mixed share is right (PSAMPLE's reading holds). What is wrong is agreement: 3x the lone main colours and 5x the
  second colours that come from nowhere. Each cell picks its colour on its own, and neighbours do not agree.
- That fits a per-cell regression to a blended colour, snapped independently. Next: how many ramp steps a lone cell
  is from its neighbours, then a confident-first discrete sampler over `LIK`'s per-cell likelihoods (no retrain).

**CONF, the confident-first sampler, on G10h** (same probe, 32 windows): mixed 0.343, a-iso **0.118**, b-new 0.325,
slots 30. Stat gaps: isolated 0.42, soft 0.31, log_colours 0.24, run_px -0.26, edge 0.04, dither 0.03. a-iso falls a
quarter, from 0.156, but is still more than twice the reals' 0.050. That leaves a train/sample mismatch: CONF hands the
model committed clean neighbours beside noisy cells, which plain training never showed it.

G10h's third eval (step ~11.8k): EMA suite 35.29, held-out 0.8604. It has levelled off. Stopped after that save.

**G10i (queue16, started 2026-11-12):** G10h plus `CLEAN=1`.
- On half the steps, the sampler's committed share of cells at that t, chosen at random, is clean in x_t, with a flag
  channel, and only the other cells are scored. The CPU check confirmed the share matches CONF's cosine schedule on
  the same t grid.
- Every eval draws with CONF. Warm start from `g10h/last.pt`; the flag's columns start at zero.
- **Expectation:** a-iso falls toward 0.07-0.09 and `isolated` toward ~0.2. Suite FD32 moves only a few points, since
  the layout half is unchanged.
- **If a-iso reaches about 0.07 or lower:** keep it, and take the coarse map out next. That is arm 2 plus the full draw.
- **If a-iso stays near 0.12:** the per-cell posterior is itself spread over ramp shades. Measure how many ramp steps a
  lone cell sits from its neighbours. If it is mostly one step, the next fix is the colour target: cross-entropy over a
  ramp-ordered palette, or the probability head (todo/196).
- **If held-out CE rises noticeably:** CLEAN steals capacity from the plain path. Drop its share to 0.25.
- The same 32 windows with the plain sampler (CONF off) give stat gaps of isolated 0.55, soft 0.43, edge 0.21 and
  run_px -0.37. CONF's 0.42 / 0.31 / 0.04 / -0.26 is therefore better on every speckle statistic, edge most of all,
  without retraining.

**G10i eval 1 (2026-11-12, ~10 min train).** EMA: stat_gap **0.388** (G10h 0.665), named_auc 0.729 (0.751),
dino_fd32 **43.4** (35.3), cooc_tv 0.143 (0.118); held-out raw 0.8918. The statistics improve as CONF promised, and
DINO gets worse by 8 points. That is above raw noise for an EMA line. Open question: is the DINO cost the
confident-first
sampler or the CLEAN training? Next: watch eval 2. If FD stays above 40, draw G10h with CONF alone through the suite to
split the cost.
EMA2 (0.9999, still mostly G10h's weights) settles the split. It scores stat_gap **0.315** (G10h's EMA2 0.719),
named_auc
**0.680** (0.743) and dino_fd32 37.9 (37.1). So the confident-first sampler costs DINO under a point and halves the
statistics gap. The fast EMA's 43.4 is CLEAN's early training moving the weights, so eval 2 decides whether that
recovers.
EMA2 at 0.680 is the best named AUC of the series so far.

G10i eval 2 (68 min of train): EMA stat_gap 0.295 (G10h 0.665), named_auc 0.753 (0.751), dino_fd32 41.3 (35.3);
EMA2 stat_gap 0.305, auc 0.720, FD 41.0 (eval 1's 37.9). FD came back only 2 of the 8 it lost, and the slow EMA is
now drifting the same way, so CLEAN's training costs DINO structure that is not coming back on its own. The stat-gap
win is mostly the CONF sampler's (eval 1's EMA2, barely touched by CLEAN, already had 0.315). One more eval as a
tiebreak; if FD is still above 39, CLEAN is dropped and G10h + CONF (stat 0.315, auc 0.680, FD 37.9) is the base.

G10i eval 3 (~95 min): EMA stat_gap 0.293, named_auc 0.706, dino_fd32 36.7; raw stat 0.245, auc 0.651, FD 34.4 -
the first raw draw under G10h's EMA (35.3) on DINO. CLEAN's DINO cost was early drift and it is gone: CLEAN + CONF
stays. Held-out raw 0.8773, shuffled caption 0.8873. Next: the cell probe on g10i/best.pt for a-iso.

**G10i cells (best.pt, CONF, 64 windows):** a-iso **0.096-0.104** (G10h 0.156, CONF alone 0.118, real 0.050), b-new
0.34 (real 0.07), mixed 0.28-0.30 (0.375). Between the two outcomes planned above. Ramp steps of lone a cells to the
nearest neighbour colour (L-rank within the window's palette): real 13.3k lone, 22% one rank, 39% <= 2, Oklab p50
0.234; G10i 25.2k lone, 35% / 55%, p50 0.171. 73% of the excess lone cells are within 2 ranks: a near shade rolled
by the commit's temperature-1 draw. Next, no retrain: `CTEMP` 0.7 / 0.5 on the commit draw; watch a-iso, and that
log_colours / slots do not collapse.

**CTEMP on G10i's best.pt (64 windows, CPU):**

| CTEMP | a-iso | b-new | mixed | isolated | soft | edge | run_px | hf |
|---|---|---|---|---|---|---|---|---|
| 1.0 | 0.096 | 0.340 | 0.279 | 0.277 | 0.190 | 0.137 | -0.126 | 0.219 |
| 0.7 | 0.085 | 0.325 | 0.278 | 0.209 | 0.225 | -0.096 | 0.021 | 0.105 |
| 0.5 | 0.075 | 0.312 | 0.255 | 0.151 | 0.278 | -0.202 | 0.161 | 0.029 |

Slots stay 28. Cooling trades speckle for over-long runs and too few edges: 0.5 overshoots run_px and edge, and soft
worsens at every step. 0.7 has the smallest worst gap (0.225 against 0.277 / 0.278). Temperature alone cannot reach
the reals' a-iso without breaking the run statistics, so the near-shade speckle is in the posterior, not only the draw.
G10i eval 4: EMA FD32 **35.66** (G10h 35.29), stat 0.344, auc 0.735; EMA2 stat 0.285, auc 0.711. Next: G10i's bench
at CTEMP 0.7 once it levels off.

**100 steps at CTEMP 0.7** (same 64 windows): a-iso 0.074, b-new 0.315, mixed 0.257; isolated 0.164, soft 0.280,
edge -0.161, run_px 0.196, hf 0.004. That is the CTEMP 0.5 row again: every sampler lever (temperature, step count)
moves along one curve, speckle against run length and edges, and soft gets worse along all of it. The sampler is
spent. What no lever touches is the b half of a cell: b-new stays 0.31-0.34 against the reals' 0.07, and mixed falls
from 0.28 to 0.26 against 0.375 as the draw cools. The second colour of a mixed cell is picked with no neighbour that
has it, so the next fix is in how b is predicted or trained, not in how it is drawn. G10i eval 5: raw FD32 33.7 (its
best), EMA 35.66 unchanged; it keeps training.

**G10j (queue17, 2026-11-12): G10i plus `BCOND=1`.** A cell's b logits were predicted apart from its a, so p(a) p(b):
a cell torn between two shades spreads b over the same shades, and the sampler's mask of the drawn a scatters b onto
a third colour no neighbour has. BCOND adds `bc(ka[a]) . kb` to b's logits (teacher-forced real a in training, the
drawn a when sampling), zero-initialised, warm from `g10i/last.pt`. CPU check: zero at init, gradient reaches `bc`.
- **Expectation:** b-new falls from 0.34 toward 0.15 or lower, `soft` (worst gap at every CTEMP) falls, mixed moves
  toward 0.375; a-iso and FD32 roughly unchanged (a's head is untouched).
- **If b-new falls but a-iso stays ~0.09:** the a half needs the same treatment across cells, i.e. the near-shade
  speckle is neighbour coordination: next, CLEAN's shown share raised (0.5 -> 1 of steps) or a 2-pass draw.
G10i stopped at its last save: EMA FD32 **33.44** (its best, under G10h's 35.29), stat 0.439, auc 0.753; EMA2 stat
0.297,
auc 0.717, FD 37.0. G10j started on the card at 98%.
- **If b-new does not move:** b's error is not the factorisation; read b's held-out CE against a's to see which half
  carries the loss.

G10j eval 1 (first run, ~10 min): EMA stat_gap **2.02**, named_auc 0.938, run_px worst, FD32 33.4; held-out raw
0.8404 (G10i 0.8628), so BCOND trains. The draw was broken: open cells' soft expectation used b's bare logits,
which BCOND has turned into a residual on badd. Fixed (b given a's argmax there) and G10j restarted from
`g10i/last.pt`, because the trainer held the old code and would have chosen best.pt by the broken eval.
Restarted G10j eval 1: EMA stat_gap 0.941, auc 0.846, FD32 **32.9** (best yet), run_px worst; raw 0.639 / 0.815 / 35.6;
held-out 0.8467.

G10j eval 2: raw stat_gap **0.368**, named_auc **0.652** (best yet, G10i EMA2 0.680), FD32 **31.1** (best yet); EMA
0.522 / 0.779 / 31.3; EMA2 0.756 / 0.851 / 34.1. The EMAs lag the new `bc` layer. Cells on best.pt (eval-2 EMA):
a-iso **0.054** (real 0.050), but mixed **0.125** (real 0.375), b-new 0.395, run_px +1.06, edge -0.65, hf -0.37:
lone colours are gone, and so are most mixed cells, so runs are too long and edges too few. Watch whether
mixed recovers in the raw weights and in eval 3; if the EMA stays flat, the U (unmixed) logit is the suspect - it
gets no badd term, so b given a may now favour "unmixed".

G10j eval 3: raw 0.541 / 0.728 / 32.3, EMA 0.569 / 0.791 / 31.8, EMA2 2.08 / 0.942 (EMA2 is G10i's weights with a
half-grown bc, a mixture no single model is). run_px stays worst. BCOND gave U (unmixed) no term in a, so whether a
cell is mixed is a's marginal while every slot's logit moves with a. **G10k (queue18):** G10j plus `bu`, U's logit
from a's key, zero-init, warm from `g10j/last.pt`. Expect mixed back toward 0.3, run_px and edge toward 0, a-iso
kept near 0.05. If mixed stays ~0.13, the collapse is exposure (b read under a drawn, not real, a): next, train b
on a sampled a for a share of cells.

**G10j looked at (best.pt EMA, first 4 bench windows, real | drawn, `scratchpad/g10j_look.py`).** Colours, palette
and the coarse layout are right in all four (the coarse map is given). What is missing is everything finer than it:
- no thin lines: the sunset's power pole and wires are gone, the pigeon has no eye, beak or outline, the portrait
  no face, the forest no text box and no leaf shapes;
- forms are blobs with ragged edges, and the insides are flat plateaus broken by patches of noise; the reals'
  dither and texture (cloud dither, foliage clusters) are replaced by flat fills;
- the suite numbers read near-parity because the statistics are local and the layout is given. The gap the eye
  sees is drawing, not colour: lines, outlines and object parts. The next fixes should target that, and the bench
  needs a structure measure (line and outline content against the reals) before G10 is called close.

**Structure statistics (`probes/structure.py`, 2026-11-13)** - what the suite misses. Exact-colour reads on the
native grid: same-colour 8-connected shapes by size; `stroke` = pixels in long-thin shapes (>= 6 px, <= 2 px wide or
under 35% of their box: lines and outlines); `outline` / `ramp` = share of colour changes with Oklab step > 0.25 /
< 0.06; `detail` = pixels off their 8 px block's commonest colour. G10j best.pt EMA against its 64 bench reals
(`scratchpad/g10_dump.py` -> `scratchpad/g10j_dump.npz`), gap = median difference over the reals' IQR:

| | stroke | mid (32-255 px) | tiny (2-3) | detail | edge | ramp | dot | big | outline |
|---|---|---|---|---|---|---|---|---|---|
| real median | 0.276 | 0.187 | 0.010 | 0.296 | 0.200 | 0.096 | 0.008 | 0.709 | 0.262 |
| G10j median | 0.048 | 0.078 | 0.021 | 0.181 | 0.129 | 0.200 | 0.014 | 0.799 | 0.194 |
| gap | **-0.89** | **-0.73** | +0.66 | -0.59 | -0.41 | +0.40 | +0.34 | +0.31 | -0.20 |
| real-real control (32/32) | 0.02 | 0.18 | 0.01 | 0.19 | 0.21 | 0.02 | 0.08 | -0.20 | -0.13 |

Logistic AUC over the ten (5-fold): **0.919** gen against real, **0.433** real against real. The reals put 28% of
their pixels in strokes, G10j 5%: six times fewer lines. Mid-sized shapes (object parts) are under half, specks
double, and the changes it does draw are soft ramps, not outlines. This is what the four samples showed, now a
number with a control: the suite's 0.65-0.75 AUC was blind to it. Noise floor from the control is about +-0.2 per
stat at n = 32; quote stroke, mid and detail as the drawing yardstick, and the AUC as the bar (0.5).

**Check (a), 2026-11-13: the coarse map carries no lines.** The structure stats on the 16 px coarse map of the same 64
real windows (`scratchpad/coarse_check.py`): stroke 0.000 (real 0.276), mid 0.000 (0.187), detail 0.000 (0.296), big
1.000. Every line, outline and object part is left to the fine model to invent from the caption and its neighbours, and
G10j draws 0.048 stroke. The gap is therefore the fine stage's to close, or a finer layout stage's (todo/198) to hand
down.

**Check (b), 2026-11-13: G10j erodes lines it is handed.** The bench reals noised to t0 and finished by `g10j/best.pt`
(32 windows, `scratchpad/g10_dump.py` with T0, then `probes/structure.py`):

| | real | t0 0.5 | t0 0.8 | from noise |
|---|---|---|---|---|
| stroke | 0.276 | 0.159 | 0.186 | 0.048 |
| dot | 0.008 | 0.041 | 0.031 | - |
| tiny | 0.010 | 0.064 | 0.053 | 0.021 |
| mid | 0.182 | 0.130 | 0.126 | 0.078 |
| AUC | | 0.857 | - | 0.919 |

Starting 80% of the way to the real still loses a third of the strokes and adds four times the specks. So the missing
lines are not only a missing layout: the fine sampler breaks lines that are already there. A layout stage alone
(todo/198) cannot fix this. Next cheap check: t0 near 1 should give the real back, and if it does not, the handling of
given cells is wrong.

**Near-identity, t0 0.98:** only 64% of pixels come back equal to the real; stroke 0.254 (lines kept), but dot 0.021,
tiny 0.040, edge 0.247 against 0.008 / 0.010 / 0.187. A start 2% from the real should be near identity, so a third of
pixels changing points at what lies after the 2 px map: G9's last hop redraws the 1 px detail, or given cells are not
kept. Next: the real 2 px map through the hop alone, against the real.

**G9's hop alone is clean; the t0 specks are CONF's commit.** The real 2 px map straight through the hop
(`scratchpad/hop_only.py`, 32 windows): pixel match 0.717 (a different, equally plausible 1 px detail), dot 0.009, tiny
0.012, edge 0.185, stroke 0.249 - the reals' own values. The specks at t0 0.98 are G10's: `draw` starts CONF's commit
mask empty at any t0, so a start 2% from the real still re-commits every cell, all of them in the last one or two steps,
each drawn alone given x. Cells committed in the same step cannot see each other's choice, and with a near-real x that
alone makes 2.3x the reals' specks. So the t0 runs read the commit schedule, not only the model, and from scratch the
same independence is the specks' likeliest source (73% of G10i's excess lone cells sat within 2 ramp ranks of a
neighbour).

**CHECK (one 2x2 phase per commit step) does not help - the specks are the model's.** G10j from scratch, the same 32
bench windows, CHECK=1 against off: dot 0.020 / 0.014 (real 0.008), tiny 0.032 / 0.022, stroke 0.057 / 0.045 (real
0.276), mid 0.070 / 0.079, structure AUC 0.909 / 0.919 (64-window baseline; n=32 noise about +-0.2 IQR). Committing no
two touching cells together, so each reads its neighbours' committed choices, left the specks as many or more. Same-step
independence is ruled out as their cause: the per-cell distributions themselves put mass on off-colour cells beside
committed ones, and no commit order removes what the model predicts. Both gaps - specks and missing strokes - are the
fine model's, and the next lever is training (todo/198's layout stage, or a structure-aware term), which needs the card
G10k holds. CHECK stays in g10e_flow.py, off.
