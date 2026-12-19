# Step back after G10t (2026-11-14): one failure seen nine times

part 1 of [Coarse to fine, part 5: Step back, then L4 and L2 (2026-11-14)](../5-l4-and-l2.md) · next: [L2: the 2 px
stage drawn cell by cell (queue31, 2026-11-14)](02-l2-the-2-px-stage-drawn-cell-by-cell-queue31-2026.md)

**What worked and what did not share one pattern.** Every success left the model only decisions that its input
nearly fixes, or made them one at a time: G9's last hop from a real 2 px map (DINO 0.652, floor 0.59-0.64), G10l from a
real 4 px map (FD32 18.6), G5's one-pixel-at-a-time texture (named 0.484), the borrowed palette. Every failure asked it
to decide many cells in one step whose right values depend on each other while the context leaves them open: G2's
masked rounds, G3's detail, G6/G8's 4 -> 2 px hop, and G10's missing strokes.

**The mechanism is the output family, not the loss or the size.** Each of these models outputs a product of per-cell
distributions. CE trains every factor to its correct marginal and says nothing about how they combine. Where the
context fixes the answer, product and joint agree. Where it does not (is the outline here or one cell over), every
cell says "probably the run, maybe the line", and:
* drawn independently, line pieces land in many places: speckle (G2, random-order CONF, G10m-o's pushes);
* drawn confident-first, the runs commit first and each one makes the line less likely: no line (CONF stroke 0.045,
  CBAR 0.018, reals 0.276);
* random order sits between the two (stroke 0.153, dot 0.034 against 0.008).
Size did not help (G3e 18.5M, G9 big 80.6M: 3% fewer nats, the same garbling) because the defect is in the
factorisation. CLEAN and CLEAN=2 helped because they fixed a different gap, conditionals trained on states the sampler
never makes (hard-cell accuracy 0.52 own-ranked against 0.61 random), and that gap is now 0.02-0.09.

**The PG nulls are the same failure.** A push on per-cell logits can only move marginals. A line needs correlated
changes in many cells at once, so "more line" through independent cells is more speckle. That is what G10m-o drew, and
anchoring it (G10q-r) left nothing the policy could change. The per-region critic (G10t) fixes credit, not this.

**Second: the layout is still borrowed.** Every number since G10h is drawn on the real 16 px map. Without it G10 was
FD32 35-38 with no objects. The caption is worth 0.009 nats of 0.785 (shuffled 0.7935). But G7, an autoregressive
layout model on whole scenes, drew real layouts with no speckle, of another scene. A sequential layout model already
makes plausible layouts, and the distribution-level goal needs plausible far more than it needs prompt-matched.

**Third: the parts are at 4 px.** The real 4 px map takes G10 from FD32 31 to 18.6, and the 4 -> 2 px hop is where
G6/G8/G9 garbled. So most of the remaining DINO gap is the 4 px level, which is exactly where parallel commits must
make the ambiguous, correlated choices (where a part's edge runs).

**What would solve it.** Make every parallel commit nearly determined, and put the sequential decisions where the
ambiguity is:
1. **A 4 px layout drawn sequentially, by an AR transformer over the whole window** (64x64 = 4,096 tokens a 256 px
   window, each the block's commonest palette slot; caption, palette and the scene's place as now). Exact CE is the
   joint's likelihood, so the loss stops being the problem. A full-context transformer, not G5's 15 px conv window,
   which is what garbled G5's objects. Then G10l's weights draw 2 px on it and G9 the last hop: both are the parts
   that already work given their input. Draw cost: 4,096 cached steps of ~20M, a few seconds on the card.
2. **PG belongs on that AR model**, where a policy can make a coherent change (RL on an AR policy is the standard,
   working case), not on the factorised fine model.
3. **The fine model may need fewer cells a step where it is unsure.** The check below says whether that is a sampler
   setting or a model change.
4. **The bench must stop handing the model the real layout.** End to end (drawn 4 px -> G10l -> G9) is the yardstick
   from here.

**Check (running, CPU): 50 against 200 steps on G10s best, CONF, 32 windows** (`scratchpad/steps_check.sh`). Four
times the steps commit a quarter of the cells each step. *Expect* strokes up and dots flat if the factorisation is the
cause: then the fine model's remaining gap is sampler time, and distilling a slow sampler is a later step. Strokes
flat says the per-cell conditionals themselves never predict the line, which puts more of the work on the 4 px stage.

## G10t stopped, L4 started (2026-11-14)

**G10t, final (step 1050, 77 min):** EMA struct 0.902, named 0.627, FD32 31.3, stat_gap 0.341, held-out 0.7869
(shuffled 0.7960). Against its start (G10s best: struct 0.906, FD32 31.9) nothing moved beyond the eval's noise, so
the per-region critic fixed credit and left the failure above in place, as predicted. Stopped at that save on the
owner's call to start the layout model.

**L4 (`scratchpad/l4_ar.py`, `scratchpad/queue28.sh`):** the step back's point 1, built as the standard design rather
than a cheap one. A decoder-only causal transformer (D 384, 12 blocks, Parti / LlamaGen recipe) over the 4,096 4 px
blocks of a 256 px window in raster order. Each token is the block's commonest a-slot, which is exactly what
`coarse()` at CPX=4 builds, so G10l (trained on that map) consumes the drawn one unchanged. Per block it sees the
previous block's palette entry, its 2D position and whether it is inside the scene. It cross-attends to the caption's
words and the palette, takes the pooled caption, the window's place and taste as a bias, and points at the scene's
palette entries. 10% condition drop. CE inside the scene only, constant LR after a 1,000-step warmup, EMA 0.9995.
Each eval draws the 128 bench windows with a KV cache (88 s) and runs them end to end (drawn 4 px -> G10l best EMA, 50
steps
-> G9 hop -> suite). This is the first bench since G10h with no real layout in it. Also printed: held-out CE with the
shuffled-caption control, and `lone4`, the 4 px speckle measure, against the reals. CPU check: cached sampling equals
teacher forcing to 1e-4, OUT is forced outside the scene, and absent slots are never drawn.

*Expect:*
- `lone4` at the reals' level from the first eval. Sequential sampling has no product-of-marginals speckle.
- Held-out CE well below the shuffled caption's, since the words carry where things go.
- End to end, FD32 below G10's 31-38 without a layout, heading toward G10l's 18.6 with the real 4 px map. That 18.6 is
  the ceiling here, as long as the fine stages are unchanged.

*If FD32 lands near 18.6:* the layout was the gap. Next is PG on L4 (point 2), then cost: fewer, larger tokens or
fewer steps.

*If FD32 stays at 30+ with `lone4` real:* the drawn layouts are coherent but wrong in kind. Read the samples, and
check whether CE is still falling. If it is, capacity or steps: scale D to 512 or add data.

*If `lone4` is high:* look for a bug in the sampler, not in the model.

**Steps check, result (G10s best, CONF, 32 bench windows, CPU; `probes/structure.py` medians; reals in brackets):**

| steps | stroke (0.276) | outline (0.278) | dot (0.008) | tiny (0.010) | mid (0.182) | struct AUC |
|---|---|---|---|---|---|---|
| 50 | 0.143 | 0.150 | 0.035 | 0.040 | 0.089 | 0.910 |
| 200 | 0.128 | 0.179 | 0.032 | 0.036 | 0.078 | 0.936 |

Four times the steps leave strokes flat, at half the reals, and move dots and outlines by a fraction of their gaps. The
AUC is no better: at n = 32 its noise is several hundredths, and the real-against-real control is 0.605. So the
factorisation is not where the fine model loses the line. Its per-cell conditionals never predict a stroke where the
4 px map leaves one open. That puts the work on the layout stage, which is where L4 puts it. If L4's end to end still
lacks strokes, the next fix is a finer layout (2 px tokens drawn by the AR model, via G10l's map) rather than a slower
fine sampler.

**L4, first three evals (raw weights; the 0.9995 EMA lags a model still falling fast and is read later):**

| train min | held-out CE (shuffled) | lone4 (real 0.062) | FD32 | named | struct | worst stat |
|---|---|---|---|---|---|---|
| 10 | 1.128 (1.130) | 0.050 | 53.7 | 0.821 | 0.959 | run_px |
| 40 | 0.806 (0.808) | 0.072 | 46.5 | 0.732 | 0.923 | run_px |
| 70 | 0.686 (0.691) | 0.033 | 35.8 | 0.817 | 0.939 | run_px |

As expected, the 4 px speckle is at the reals' level from the first eval. End to end, FD32 is already at G10's level
without a layout (35-38) and still falling. The open sign is `lone4` dropping below the reals', with `run_px` the worst
statistic. If that persists, the layouts are too flat, the classic AR failure of sampling the mode of long runs.
The fix to try is temperature or top-k on the AR sampler, which costs no retrain.

**L4, evals 4-6, EMA (caught up by 130 min; it now beats the raw weights' CE):**

| train min | held-out CE (shuffled) | lone4 (0.062) | FD32 | named | struct | stat_gap |
|---|---|---|---|---|---|---|
| 100 | 0.664 (0.669) | 0.144 | 41.6 | 0.629 | 0.905 | 0.326 |
| 130 | 0.618 (0.626) | 0.052 | 37.5 | 0.764 | 0.903 | 0.554 |
| 160 | 0.602 (0.610) | 0.044 | 34.5 | 0.763 | 0.908 | 0.543 |

FD32 is at 34.5 end to end and falling. That is already better than G10 without a layout and within reach of G10's
31-32 with the real 16 px map, but far from the 18.6 that the real 4 px map gives. The caption's worth is growing:
0.008 nats, against G10's flat 0.009 of a larger loss. `lone4` at T = 1 fell from noisy to slightly flat as training
went on.

A CPU temperature sweep was run on the 100-min checkpoint, when `lone4` was 0.138 (slots 27.9 a window against the
reals' 25.4). It was stopped: the CPU end to end took over an hour per temperature, and the checkpoint's question went
stale once the EMA's `lone4` dropped below the reals'. Temperature is a sampler knob, so it is tuned on the final
weights, on the card.

**L4 at step 14,150: guidance sweep and the chain's ceiling** (`scratchpad/l4_temp.py`, card, EMA, T 1; floor =
128 other reals against the bench, evaluation.md):

| layout | FD32 | named | struct | cooc_tv | stat_gap | lone4 (0.062) |
|---|---|---|---|---|---|---|
| L4, cfg 1 | 35.7 | 0.760 | 0.901 | 0.218 | 0.390 | 0.053 |
| L4, cfg 1.5 | 35.1 | 0.729 | 0.889 | 0.204 | 0.425 | 0.051 |
| L4, cfg 2 | 35.3 | 0.748 | 0.908 | 0.196 | 0.331 | 0.055 |
| L4, cfg 3 | 34.0 | 0.711 | 0.894 | 0.177 | 0.329 | 0.069 |
| the bench reals' own 4 px map | 18.9 | 0.764 | 0.874 | 0.122 | 0.399 | 0.062 |
| floor (other reals) | 7.9 | 0.45 | ~0.5 | 0.165 | 0.11 | 0.062 |

(The struct floor is the chance level of a C2ST. It has not been measured.)

Guidance helps only a little (FD32 -1.7 at cfg 3), because the caption is worth little to the model: 0.008 nats of
0.60. The chain is sound: with the real map it reproduces G10l's 18.6. The real-map row also splits the gap in two:
- **The layout gap (FD32 34 against 18.9) is L4's.**
- **Named and struct are the fine stages'.** With the real map they are no better than with L4's (0.764 / 0.874
  against 0.711-0.760 / 0.889-0.908). So no layout model can move those two. They belong to G10l + G9, which with a
  *copied* layout are still 11 FD32 above the floor.

The 18.6 "ceiling" is therefore not the target. The real map makes each draw a near-copy of the very real it is
scored against. A non-copying generator has to reach the floor, 7.9. That leaves two gaps of comparable size, and
both need fixing. L4 keeps training while its CE falls, and the next design question is the fine stage.
