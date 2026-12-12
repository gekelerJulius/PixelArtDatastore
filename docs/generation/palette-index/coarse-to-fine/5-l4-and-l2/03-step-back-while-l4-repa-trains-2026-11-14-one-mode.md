# Step back while L4 REPA trains (2026-11-14): one model, data, speed, metrics, code

previous: [L2: the 2 px stage drawn cell by cell (queue31,
2026-11-14)](02-l2-the-2-px-stage-drawn-cell-by-cell-queue31-2026.md) · part 3 of [Coarse to fine, part 5: Step back,
then L4 and L2 (2026-11-14)](../5-l4-and-l2.md)

Facts checked on CPU while queue36 trained:
- The store has **1,952,705** gated, lossless, live scenes at 128-512 px. Training uses **146,073** of them. The cut
  is the one that needs both a qwen3-vl caption (479k have one) and a taste score (727k) at taste >= 3. A further
  686,734 lossless scenes are over 512 px, which the 512 cap drops, although big scenes are the goal.
- L4 has seen ~2 epochs (18k steps at batch 16 over 144k). So data is not binding yet, but it will be about 10x into
  a 72 h run (~300k steps, ~34 epochs).
- The card is at 98-100% and 194 W of 200 during training, and nothing is compiled. The step is compute, not input.
- The bench colours every drawing from its own real's palette (`T.fill(.., b["own"])`). The palette is an oracle in
  every number above, by design (palette after structure).
- `flex_bench.py`: one AR at 1 px is 1.5 s/sample a train step even with hybrid attention, and global attention over
  65k pixels is out of reach. G9 is already at the floor given the right 2 px cells.

Ranked answers:
1. **Data (largest, cheapest).**
   - Score taste on every scene. It is a model over stored vectors, so it is CPU minutes.
   - Train on uncaptioned scenes through the caption-dropped path, which already exists for cfg. Better: condition on
     the stored SigLIP2 image vector, which every row has (see 2).
   - Take 256 windows from the >512 scenes. The window's place is already in `geo`.
   - Together this is ~13x the scenes, before any new captioning. Captioning the rest is ~5 days of card at 200/min,
     so it is not worth it before the vector condition is tried.
2. **Objects and caption following.** The caption explains 1.4% of held-out CE: a sparse text signal spread over 4,096
   tokens. REPA tests whether denser internal targets fix that.
   - If it does not, the next structural step is unCLIP's split. Condition L4 on the scene's SigLIP2 image vector, which
     is dense and exists for all 2M rows. A small prior then maps caption to vector. The prior is cheap, because the
     text and image vectors share a space.
   - Yardstick: the caption share of CE and cap_r1, against REPA's.
3. **One model or three.** G9 is solved and cheap, so there are two models that matter.
   - One AR over 1 px cannot keep global attention.
   - Coarse-to-fine is how scale-wise AR models work (VAR). L4 and L2 already share D, depth and heads, so one network
     with a scale embedding, trained on both levels, is a retrain, not a redesign.
   - Do it only if sharing measures better. One codebase first.
4. **Speed.**
   - Try `torch.compile` on the block stack. The card is saturated in eager mode, so fused kernels are the lever.
   - Skip the tokens outside the scene, which are computed and then thrown away.
   - Both are a 5-minute card bench, run at the next restart and never beside the trainer.
   - Model size is fine: 29.7M params, and drawing is ~1.4 s a window.
5. **k-means, and e-means** (owner, 2026-11-14). e-means is arXiv 2611.09501 (FAIR, Nov 2026): mini-batch k-means
   with exponentially averaged centroid sums and counts, a cosine step schedule, and dead-cluster revival.
   - It beats Lloyd's 25-epoch loss in 1.4-2.6 epochs, 10-45x GPU wall-clock, with its decay and batch set by a
     fitted scaling law instead of a sweep.
   - Its code is in faiss `contrib/e_means`. Our pip faiss 1.15.0 does not ship it.
   - Its regime is many high-dimensional vectors and large k. That is our 2M x 1152 SigLIP2 table, not the 3-d
     colours, where the paper says its laws are not tuned and plain k-means is already seconds.
   - **New use it makes cheap:** a discrete content code. Each scene's SigLIP2 cluster id (k ~ 4-16k) is a condition
     the AR model reads, and a caption-to-cluster classifier is the prior, as in point 2 but discrete.

   Three uses:
   - todo/194's colour vocabulary, which replaces the oracle palette above.
   - k-means over SigLIP2 vectors, to balance sampling across content clusters. Recolours and near-copies over-weight
     some clusters, and CLAUDE.md calls that a sampling problem.
   - Per-cluster coverage in the eval.
6. **Cheap metrics** for the suite, all on features already computed:
   - precision / recall (or density / coverage) on DINO and CLIP, which separates "too uniform" from "missing modes";
   - a logistic-regression two-sample test (C2ST AUC) on frozen CLIP and DINO features, which is the goal's own
     criterion;
   - CLIP text-image cosine against the caption, which reads caption following directly;
   - per-cluster coverage (5).
7. **Code.** The scratchpad has 174 scripts. l4_ar, l2_ar and g10e_flow each carry their own train loop, checkpoint
   clock, stop file, EMA, bench and eval. Fold them into one `pad/gen` AR package: one net class with a scale argument,
   one bench, one train loop, one eval that calls the suite. Cut over in a worktree at the next restart. queue37 still
   runs `l4_ar.py` and `l4_chain.py`, so neither is edited in place.

### L4 REPA, first hourly eval (queue36, step ~20.9k, ~75 min of REPA)

EMA, cfg 3, T 1, through L2 at 0.85 and G9, against the pre-REPA EMA (`ema0`, step 16,400):

| | held-out CE | caption share | stat_gap | named | cooc_tv | dino_fd32 | cap_r1 | struct | clip_fd32 |
|---|---|---|---|---|---|---|---|---|---|
| ema0 | 0.5845 | 1.39% | 0.275 | 0.634 | 0.221 | 35.55 | 0.023 | 0.656 | 17.41 |
| REPA 1 h | 0.5761 | 1.53% | 0.407 | 0.628 | 0.174 | 31.73 | 0.039 | 0.705 | 16.22 |
| floor | | | 0.11 | 0.45 | 0.165 | 7.9 | | ~0.5 | |

Moving the right way:
- cooc_tv is near the floor.
- Both FDs are down, by 3.8 DINO and 1.2 CLIP.
- cap_r1 rose from 3 to 5 of 128.

These are one bench of 128 at one hour, so each move is inside what a single eval can wander. Struct moved the wrong
way (0.656 to 0.705), and so did stat_gap (0.28 to 0.41, still under 1). Read the trend over the next evals before
deciding anything.

### Variety numbers in the suite (2026-11-14, todo/200)

`probes/gen_metrics.Suite.cheap` now reads four numbers off 64 spherical k-means centres of the training scenes'
stored SigLIP2 vectors (`scratchpad/sig_k64.npy`; faiss, 6 s; cluster sizes 559-4,431):
- `sig_var`: trace of the draws' SigLIP2 covariance over the reals';
- `sig_spread`: mean cosine distance to the nearest centre, draws over reals;
- `sig_clusters`: distinct clusters hit, draws over reals;
- `sig_hit`: the share of draws whose cluster is their own real's.

The first three are ratios, so 1 is the target. Check on CPU:

| set | sig_var | sig_spread | sig_clusters | sig_hit | dino_fd32 |
|---|---|---|---|---|---|
| 128 other reals (floor) | 1.012 | 0.993 | 1.05 | n/a | 7.9 |
| the bench reals themselves | 1.000 | 1.000 | 1.00 | 1.000 | 0.0 |
| one real repeated 128x (collapsed) | 0.000 | 1.339 | 0.025 | 0.016 | 110.9 |

At n = 128, real-vs-real moves each ratio by about 0.05, so a draw's variety reads as short when it is under ~0.9.
`sig_hit` by chance is ~0.02. Every eval from the queue37 resume on prints them.

### Variety of the chain's draws (queue38, L4 step ~20.7k EMA, cfg 3)

| L4 T | sig_var | sig_spread | sig_clusters | sig_hit | dino_fd32 | struct | named |
|---|---|---|---|---|---|---|---|
| 1.0 | 0.520 | 1.264 | 0.375 | 0.141 | 30.7 | 0.687 | 0.658 |
| 1.1 | 0.398 | 1.187 | 0.275 | 0.133 | 44.5 | 0.909 | 0.802 |
| floor | 1.012 | 0.993 | 1.05 | ~0.02 by chance | 7.9 | ~0.5 | 0.45 |

**The draws have half the reals' SigLIP spread and land in 3/8 of their clusters,** while sitting 26% further
from the nearest centre. Each of those three ratios is about ten floor-widths off. This is the largest gap the
suite shows that FD does not name on its own. The draws are a few off-manifold kinds of image, not the reals'
spread of subjects.

Heating the sampler *lowers* variety (0.40 at 1.1). The missing modes are not a temperature artefact: extra
sampling noise pushes every draw towards the same noisy look. sig_hit at 0.14 is ~7x chance, so the caption steers
the draws a little.

**What this changes:**
- todo/200's cluster code goes up. Conditioning L4 on the scene's cluster forces coverage by construction.
- Before that, read REPA's next evals: its SigLIP head (cos 0.86) is the existing pull toward the scene's own
  vector, and `sig_clusters` is the number it should move.
- The next eval also logs which clusters the draws fall into.

### L4 step speed (todo/201 bench, queue38)

`torch.compile` takes L4's step from 0.744 to 0.609 s (-18%) at 3.1 GB. Dropping activation checkpointing runs out
of memory at batch 16, compiled or not. REPA's DINOv3 forward is 0.024 s a batch, 3% of the step. Compile goes
into the next restart (data v2, todo/199). Until then, the queue38 resume runs eager: compile goes in with a logits
check, not as an edit
to a file the queue is about to load.

### L4 REPA, later eval (queue38, step 24,950, ~5.6 h of train time) and the switch to CLU

| | held-out CE | caption share | stat_gap | named | cooc_tv | dino_fd32 | cap_r1 | struct | clip_fd32 | sig_var | sig_clusters |
|---|---|---|---|---|---|---|---|---|---|---|---|
| REPA 1 h | 0.5761 | 1.53% | 0.407 | 0.628 | 0.174 | 31.73 | 0.039 | 0.705 | 16.22 | | |
| REPA step 24,950 | 0.5698 | 1.57% | 0.249 | 0.591 | 0.175 | 30.82 | 0.031 | 0.684 | **15.87** (best) | 0.497 | 0.350 |

The FDs, stat_gap and named are still falling slowly, and the trunk keeps REPA's direction. Variety did not move:
- sig_clusters is 0.350 against 0.375 for the T 1.0 draws before;
- sig_var is 0.50 against 0.52;
- the top three clusters still hold 30% of the draws.

So REPA's SigLIP head does not buy coverage, which was the reading
[todo/200](../../../../../todo/200-siglip-cluster-code.md)
waited on. queue39 warm-starts from this `last.pt` with CLU=1. CLU is a zero-initialised embedding of the scene's 64-way
SigLIP2 cluster, dropped 10% of the time.

Expectation: sig_clusters ≥ 0.8 and sig_var ~0.8, with clip_fd32 under 15.87.
- If coverage rises and spread stays low, the gap left is variety within a cluster.
- If coverage does not move, the code has to reach every block (adaLN), not only the bias.

### CLU, first hourly eval (queue39, step 29,250, ~1 h after the warm start)

| | held-out CE | caption share | stat_gap | named | struct | dino_fd32 | clip_fd32 | sig_var | sig_clusters | sig_hit |
|---|---|---|---|---|---|---|---|---|---|---|
| REPA step 24,950 | 0.5698 | 1.57% | 0.249 | 0.591 | 0.684 | 30.82 | 15.87 | 0.497 | 0.350 | 0.125 |
| CLU 1 h | 0.5653 | 1.51% | 0.399 | 0.677 | 0.727 | 31.28 | 16.49 | 0.513 | 0.400 | 0.125 |

The draws' coverage moved only from 0.35 to 0.40, against the ≥ 0.8 expected. sig_hit did not move at all, so the
code is not yet steering a draw into its scene's cluster. The rest is within one bench's wander, slightly the wrong way.

The code is not small. Its EMA rows have norm 0.84, against a spread of ~1.5 for the caption term it is added to
(`txt` applied to stored image vectors as a stand-in), and that norm is still growing.

Two things could explain the weak steering:
- One bias added once may be too weak a channel.
- Training keys the code by the whole scene's cluster, while the bench keys it by its 256 crop's cluster.

Next: one more hourly eval.
- If sig_clusters is under 0.5, the code goes through adaLN in every block (the planned fallback).
- If sig_clusters is past 0.6, let it run.

## CLU's second eval, and where the chain loses its variety (2026-11-14)

CLU's second hourly eval (queue39, step 33,500): clip_fd32 **14.616** (best so far), sig_clusters 0.425, sig_hit 0.141,
stat_gap 0.553, struct 0.754. Stopped there into `scratchpad/l4c/` for the test below.

Two thirds of the chain's draws fall in three SigLIP2 clusters (27 desert/dusk, 18 sunset mountains, 52 forest/cave)
that hold 7% of training scenes; training data is near-uniform over the 64 clusters (largest 3.0%). `l4_where.py`
feeds each stage the bench's real input in turn (128 bench scenes, T2 0.85 unless stated):

| arm | sig_clusters | sig_hit | cluster 27 draws/reals | dino_fd32 |
|---|---|---|---|---|
| real 2 px cells -> G9 | 0.975 | 0.883 | - | 1.50 |
| real 4 px layouts -> L2 -> G9 | **0.650** | **0.281** | 40/11 | 23.4 |
| same, L2 at T 1.0 | 0.625 | 0.320 | 36/11 | 28.8 |
| same, L2 at T 0.7 | 0.625 | 0.281 | 42/11 | 20.8 |
| L4 (with cluster code) -> L2 -> G9 | 0.350 | 0.133 | 54/11 | 31.2 |
| L4, no code -> L2 -> G9 | 0.500 | 0.141 | 46/11 | 31.4 |

G9 keeps the variety; **L2 loses most of it even from real layouts**, and temperature does not move it. L4 halves it
again, and the cluster code shows no steering at this bench size (0.35 with, 0.50 without; 128 draws).

It is not colour (`l2_tokcheck.py`, same real layouts): mean L band 7.81 against the real cells' 8.03, dark share 0.250
against 0.244, slot-0 share 0.726 against 0.716, no token outside the donor's palette. It is detail: **edge density
0.178
against 0.248** (28% fewer token changes between neighbours), 63% pixel agreement with the real cells. In the sheet
(`scratchpad/l2_tokcheck.png`) carvings, outlines, text and window grids smudge, and flat skies take horizontal streaks.
A smudged scene reads to SigLIP as a generic dusky landscape, which is the drift into 27/18.

L2 had trained 7,000 steps (CE 1.02 -> 0.957 over its last 2,000, still falling) against L4's 33,500, so queue41
resumes it. Expect: CE under 0.9 and edge density towards 0.21 within ~4 h; real4 sig_clusters past 0.75. If CE flattens
and the edges do not come back, the stage itself is the limit (raster AR at 2 px: the streaks are its signature), and
the
next step is a structural change to L2, not more steps.
