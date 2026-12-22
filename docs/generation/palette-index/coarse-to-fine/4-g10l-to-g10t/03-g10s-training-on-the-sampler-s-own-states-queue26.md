# G10s: training on the sampler's own states (queue26)

previous: [G10o: the advantage scaled by the batch, not the group
(queue22)](02-g10o-the-advantage-scaled-by-the-batch-not-the-gro.md) · part 3 of [Coarse to fine, part 4: G10l to G10t:
structure, PG and the sampler's own states (2026-11-13)](../4-g10l-to-g10t.md)

G10j's EMA warm start with `CLEAN=2` and no PG. The CLEAN half of each batch draws sampler step i in proportion to
the cells CONF commits there and takes t = tgrid(50)[i]. The cells already committed before step i are the top
share by a no-grad pass's own most-likely-slot log p, so each training state looks like the sampler's own state. The
extra no-grad forward is on every row, a ~+30% step cost.

*Expect:* the held-out flow loss (read at the training t distribution) stays at 0.794 ± 0.002, because the other
half of the batch is unchanged. struct_auc drops below 0.93 and FD32 below 30 within two evals if the hard cells
were the gap. Re-run `mask_shift.py` on best.pt: the hard-cell accuracy at the 0.95 share should pass 0.5 (G10j 0.360).

*Next:*
- If the hard cells improve and the suite follows, run G10t: `PG_DENSE` from G10s's best.
- If the hard cells improve and the suite does not, the hard cells are not what the critics read. Then go to output
  locality (review point 3: a smaller patch, or a conv head that reads neighbours' picks).
- If the hard cells do not improve, the model lacks the capacity for them at a 16-cell token. That points at point 3
  too.

`PG_DENSE=1` is in (CPU check: region (r, c) lands on cells 8r..8r+7, 8c..8c+7). G10t runs it with G10r's settings.

*G10s, first eval (step 1000, 7.3 min; a CE step is ~0.45 s, so evals come every 1000 steps):*

| | struct | FD32 | named | stat_gap | held-out |
|---|---|---|---|---|---|
| ema0 (G10j) | 0.944 | 31.8 | 0.798 | 0.601 | 0.7948 |
| raw 1000 | 0.934 | 29.3 | 0.630 | 0.824 (isolated) | 0.8218 |
| ema 1000 | **0.928** | 31.2 | **0.704** | **0.424** (soft) | — |

This is the first push in the G10 line to move the EMA past its noise band. In 1000 steps, named fell 0.09 and
struct fell 0.016. The raw weights are rougher (stray cells: worst stat isolated). Held-out loss rose 0.027 because it
is
read at plain states, which now get half the batch.

*G10s, second eval (~40 min):* EMA struct **0.920**, named **0.643**, stat_gap **0.400**, FD32 31.2, cooc_tv 0.124
(G10j 0.161), held-out 0.7915 at the first eval (below G10j's 0.7948, so the plain states did not get worse on the
EMA). The raw weights wander (named 0.792, held-out 0.838), but the EMA still improves on every axis but FD32. Evals
come on the 30-min save clock: the first lands at 10 min, then one every 30.

*mask_shift on G10s's best.pt (eval 2; `scratchpad/mask_shift_g10s.out`, 32 windows):* the hard cells did **not** move
where the review said they would. The confident-context hard-cell accuracy, G10j to G10s:

| Share | G10j | G10s | Own input |
|---|---|---|---|
| 0.50 | 0.436 | 0.458 | 0.10 |
| 0.80 | 0.304 | 0.328 | 0.15 |
| 0.95 | 0.360 | 0.349 | 0.40 |

The model still reads the last hard cells worse than its own noisy input does. The +0.02 mid-draw gain is about the
probe's resolution on ~70k-180k cells × 32 windows, which are correlated within a window.

So the suite's gain (named 0.798 -> 0.643) is real, but it does not come through the mechanism the review named. The
likelier route is the mid-draw one: committed cells now sit in confidence-shaped patterns, as they do at draw time.

The late hard cells look like a capacity or locality limit, not a coverage one. Even with every step at its states,
the one-Linear 16-cell head cannot tell them apart. That makes review point 3 (output locality) the next structural
question, whatever G10t does.

**Correction to the review's point 1 evidence.** `mask_shift.py` ranked the "confident" cells by the model's log p
of the *true* slot. That ranking leaves open exactly the cells the model gets wrong, so their low accuracy was
partly the selection, the circular-label trap CLAUDE.md warns about. `RANK=own` ranks by the model's own most-likely
slot, as CONF and `CLEAN=2` do (`mask_shift_own_g10{j,s}.out`). Hard-cell accuracy, confident context:

| Share | G10j | G10s | Own input | G10j, random context |
|---|---|---|---|---|
| 0.50 | 0.518 | **0.541** | 0.106 | 0.611 |
| 0.80 | 0.442 | **0.452** | 0.154 | 0.512 |
| 0.95 | 0.480 | **0.499** | 0.374 | 0.501 |

Under a fair ranking the model beats its own noisy input at every share, so "worse than reading its own input" was the
artefact. What survives is the context shift: confidence-shaped context costs 0.09 / 0.07 / 0.02 against random context.
It is largest mid-draw, which is where G10s has gained (+0.023 / +0.010 / +0.019). That matches the suite moving while
the
late cells barely do.

So `CLEAN=2` works through the mid-draw shift, and the gain is small per cell but compounds over the draw. The
locality inference above (written from the circular numbers) is withdrawn. Nothing measured now says the head cannot
represent the late cells.

*G10s, third eval (~70 min):* EMA struct 0.923, named 0.748, stat_gap 0.453, FD32 32.1, held-out **0.7902** (the line's
lowest). The raw weights: struct 0.913, named 0.615, stat_gap 0.521. Named moves 0.643 -> 0.748 in 30 min; at EMA 0.999
(a ~5-min half-life of CE steps) that is weight drift plus
bench noise, so a single named reading carries little. The steady signal is
struct: 0.928 / 0.920 / 0.923 against the 0.938-0.948 band of five runs that did nothing. The held-out loss keeps
falling, so G10s keeps the card.

*G10s, fourth eval (~100 min):* EMA stat_gap **1.765** (worst run_px), named 0.909, struct 0.940, FD32 32.5. Held-out
loss stayed at 0.7903. (The run's EMA is the default 0.999, a ~700-step half-life, about 5 min of CE steps, so the EMA
can swing between evals; the weights were checked against the draw anyway)
(`scratchpad/draw_cmp.py`, CPU, the bench's first 16 windows, seeds 0 and 1, 2 px maps before the hop):

| | same as right neighbour | lone cells | slots a window |
|---|---|---|---|
| reals | 0.831 | 0.024 | 24.5 |
| G10j | 0.902 / 0.900 | 0.029 / 0.028 | 24.5 / 23.8 |
| G10s eval 2 | **0.879 / 0.879** | 0.035 / 0.036 | 24.8 / 24.1 |
| G10s eval 4 | 0.890 / 0.889 | 0.031 / 0.031 | 24.1 / 24.2 |

The eval-4 weights draw no collapse; they sit between G10j and eval 2, stable across seeds. So the 1.765 is mostly the
bench's draw, whose worst-statistic gap is a max that one flooded window can set.

Still, the flatness G10s had removed (0.902 -> 0.879, about a third of the gap to the reals' 0.831) is drifting back. If
eval 5 confirms it, G10s's best is the eval-2 checkpoint, and the gain decays as the EMA averages past it.

*G10s, fifth eval (~130 min):* EMA struct **0.913**, named **0.621**, stat_gap 0.554 (isolated), FD32 31.6, held-out
**0.7875**. All three are the line's best. Correction to the fourth eval: its EMA held-out loss was 0.8024, not
0.7903 (that figure was eval 3's), so at eval 4 the weights did spike as well as the draw. Eval 5 recovered past it.
The EMA's path is noisy at 30-min resolution but trends down on struct (0.944 -> 0.928 -> 0.920 -> 0.923 -> 0.940 ->
0.913). best.pt is now eval 5. G10s keeps the card while struct keeps setting new lows.

*G10s, sixth eval (~160 min):* EMA struct 0.920, named 0.792, stat_gap 0.761 (run_px), FD32 **30.9**. struct over
evals 1-6 reads 0.928 / 0.920 / 0.923 / 0.940 / 0.913 / 0.920, a level near 0.922 against G10j's 0.938-0.948 band.
Named swings 0.62-0.79 between neighbouring evals, so on this bench it carries no per-eval signal. G10s looks
plateaued at struct ~0.92.

G10s stopped at step ~24k (177 min). struct had sat at ~0.92 for four evals, and best.pt is eval 5 (kept as
`eval5.pt`; last.pt resumes it). Held-out was still falling (0.7849), so G10s can be resumed if G10t shows the
push is still not the lever.

### G10t: per-region critic reward (queue27)

G10s's eval-5 EMA, plus G10r's PG (positive-only, KL 1 to the EMA, dynamic critic steps, gate 0.6, stray-cell stop) with
`PG_DENSE=1`. The critic keeps its 16x16 map, and each 8x8-cell region's committed picks get that region's advantage
over the group's draws. `CLEAN=2` stays on.

*Expect:* if one shared scalar was why six PG runs were noise, G10t moves the EMA within the first two 50-step
evals (~100 steps a 30-min eval at PG's rate). The criterion is struct under 0.90 or stat_gap held, with lone cells
under
the 1.5x stop. A seventh null puts the critic push down for good. The card then goes to resuming G10s and to what
CLEAN=2 suggests next: the sampler's states with self-conditioning as the sampler feeds it.

*G10t, first two evals (10 and 40 min, ~600 PG steps):*

| | struct | named | stat_gap | FD32 | held-out |
|---|---|---|---|---|---|
| G10s eval 5 (start) | 0.913 | 0.621 | 0.554 | 31.6 | 0.7875 |
| raw 150 | 0.897 | 0.603 | 0.400 | 29.6 | 0.7861 |
| ema 150 | 0.907 | 0.622 | 0.465 | 30.9 | 0.7863 |
| raw 600 | **0.895** | 0.623 | 0.512 | 33.9 | 0.8728 |
| ema 600 | 0.906 | 0.619 | 0.389 | 31.9 | — |

The region critic starts at chance (per-region accuracy 0.51) and reaches the 0.6 gate only around step 350, so eval 1
is nearly push-free. After the push starts, the raw struct holds at 0.895, the lowest raw reading of the line, with
the lone cells at the reals' level (0.03-0.07 against 0.04-0.06). But the raw held-out loss rose 0.087 and KL spiked
(0.29, 0.39), so the push is pulling the raw weights away from the data's likelihood. The EMA sits where it started.
That is not a result yet: the next two evals decide whether the push is moving struct or only the loss.
