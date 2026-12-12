# Soft rounds, gibbs, and diffusion (2026-11-15)

previous: [What could still stop L2 learning the data (review,
2026-11-15)](01-what-could-still-stop-l2-learning-the-data-review.md) · part 2 of [Coarse to fine, part 7: Review of L2,
and the samplers (2026-11-15 morning)](../7-l2-review-and-samplers.md) · next: [More samplers: remask, conf, eb, KEEP4
and per-level temperature (owner, 2026-11-15 08:35)](03-more-samplers-remask-conf-eb-keep4-and-per-level-t.md)

The owner asked whether the ANY soft sampler is just diffusion again. Mostly, yes. Soft rounds hold a distribution
per cell, sharpen it on a schedule (tau 1 -> 0.05) and redraw every cell in parallel each round, with Gumbel noise
breaking ties. That is a simplex or discrete diffusion, of the SSD-LM and CDCD family. Two things differ from the
diffusion we ran before (G10). The state is the palette index, not RGB, so a step cannot invent a colour. The
network also reads the 4 px layout and its own soft state, not a noised image. The weak point is the same: **every
cell is updated from a factorised per-cell distribution in one go**. Two neighbours can each pick a plausible value
that makes no sense together. That is how G10 got speckle and broken lines, and soft may repeat it.

Gibbs is a different family, MCMC. It commits one far-apart lattice of cells at a time, each read given every other
cell's hard value, so the joint is right in the limit. Its own weakness is slow mixing: a structure that is wrong as a
whole, such as an outline one cell out of place, has to be moved one cell at a time through improbable states.

**The hybrid (queued, queue48c, after the refine probe and before L4 SIGC).** A soft draft, then one gibbs sweep
(`SWEEPS=1`, `init=` the soft cells, skipping the lattice pass). Soft lays the global draft cheaply. Gibbs then
re-reads each cell given hard neighbours, which is where a factorised draft goes wrong. `HYBRID=1` in
`scratchpad/l2_probe.py`.

*Expect*: lone cells drop from soft's level towards the real 0.061, and x/y run lengths move towards the real 1.07.
The draw takes roughly soft's time plus a fifth of plain gibbs. *Next*: if the hybrid matches gibbs' stats in half its
time, it is the ANY sampler. If it matches soft, one sweep is too few, so try `SWEEPS=2`. If gibbs alone wins
anyway, keep gibbs and drop soft.

**Later: correction moves (owner's idea, todo/204).** Gibbs' slow mixing on a misplaced line could be taken away by a
dedicated correction round. The model outputs a mask of cells and a simple transform, such as "shift one cell left".
The masked cells move together, and a gibbs round fills whatever the move emptied. Training pairs are free: apply a
wrong move to a region of real cells and teach the inverse. It waits until ANY has won or tied raster and the draws
still show lines out of place.

### What moves sig_clusters, and what data v2 trains on (CPU check, 2026-11-15 07:50)

`sig_clusters` is the share of the bench reals' 40 distinct SigLIP crop clusters (of 64) that the 128 draws reach,
so 0.725 -> 0.800 is 29 -> 32 clusters. Across evals 1-5 the change is cluster 18: 24-25 draws falling to 17 against
its 14 reals. Cluster 27 holds 35-39 draws against 11 reals and does not move. Both labels are per crop, from the bench
reals' own crops on CPU (10 and 14 reals there, 11 and 14 in the suite's bf16).

* **Cluster 27** is flat, few-colour drawing: silhouettes, large single-colour fields, simple shapes. Its reals have
  4-61 colours, median 12, against 26 for all 128 bench crops. Draws that land there three times too often are too
  flat. This fits run_px being the worst statistic. It is an inference, as no draw set is saved.
* **Cluster 18** is skies and landscapes with dithered detail (5-53 colours). It was over-drawn and is easing.

**Data v2 is not a scene set.** `l4_data2.py` takes every gated lossless image with a short side of at least 128, so
it holds portraits, fan art, sprite sheets and fan-game sprites as well as scenes. Clustering the stored whole-image
vectors of all 2.55M rows:

| | share in the 19 clusters with no bench scene | TV distance to the bench's cluster mix |
|---|---|---|
| v1 (146k, taste >= 3, captioned) | 23.3% | 0.340 |
| v2 (2.41M new rows) | 30.7% | 0.624 |
| the training mix (uniform over both) | 30.3% | 0.604 |

v2's three largest clusters (30, 31, 36: 19.6% of training) have no bench scene at all. A look at seven random rows
of each shows character portraits and fan art, sprite sheets, and fan-game character sprites. Bench clusters 27, 18
and 52 are 3.1%, 7.8% and 4.7% of the bench but 0.5%, 0.3% and 0.4% of v2. The bench gives 128 samples over 64 bins,
so a same-distribution TV is itself about 0.3: v1 sits near that floor, and v2 is far above it.

So 94% of the rows L2 and L4 train on come from a different mix than the target. Over-drawing flat cluster 27 could
be the pull of flat-background fan art and sprites, but that is not shown. The ANY-vs-raster comparison keeps v2 on
both arms, so it stays fair. The 72 h L4 run is where the mix matters.

*Next*: weight the sampling so the training cluster mix matches the scene mix. The weight per row is p(cluster | v1)
/ p(cluster | train), from the stored vectors, with no rebuild. v1 is the reference, not the bench, because 128
samples are too few to set 64 weights. *Expect*: draws leave cluster 27 and sig_hit rises, at equal train time.

**Built and queued (queue48f, 07:50).**
* `CLUW=1` in `l4_ar.mix`, on for the 72 h L4 SIGC run. Each row is repeated p(stratum | v1) / p(stratum | pool) times
  in expectation. A stratum is a SigLIP cluster crossed with `scene_p >= 0.5` (`strata.npy`). Weighting by cluster
  alone was not enough. It matched v1's cluster mix to 0.0002 TV, but a 28-row weighted v2 sample was about 11 of 28
  scenes by eye: v2's clusters mix scenes with sprite sheets, objects and tilesets that sit close to them in SigLIP.
  With strata, the mix is 0.0002 TV from v1, scene_p >= 0.5 is 79.2% of draws (v1 79%), and v1 rows are 19.6% of
  draws. There are 738k effective rows of 2.55M, and the largest weight is 7.9. By eye, a weighted v2 sample is about
  14 of 28 scenes, and so is a v1 sample (`scene_p` is generous). The weights match v1, which is what they are for.
  v1 itself is only about half scenes by eye, which is a fact about the bench's source, not something this changes.
* `EVAL_SEEDS` in `l2_ar.py`: raster eval5 redrawn on seed offsets 1000 and 2000 once raster stops. This is the
  suite's spread between draw sets.
* `scratchpad/l4_condprobe.py` (`EVAL_GRID` in `l4_ar.py`): just before L4, l4s1 drawn with each real's own vector at
  cfg 1, 3 and 6 at T 1.0, and cfg 3 at T 1.1.

### Is coverage a caption-following problem? (owner, 2026-11-15)

The owner's argument: the caption says which cluster a scene belongs in, so a model that follows it lands in its real's
cluster (sig_hit), and coverage follows. That holds by construction. With paired draws, sig_hit 1 forces
sig_clusters 1. At the chain level, coverage is mostly a symptom of not following the condition. From captions the
chain's sig_hit is 0.13-0.15 and cap_r1 0.02-0.03. From real layouts they are 0.37-0.41 and 0.13-0.16. The caption
explains 0.4-0.55% of L4's held-out loss and 0.25% of L2's.

One result says the caption text is not the whole problem. l4s1 drew with each bench real's **own** stored SigLIP2
vector, a condition that names the cluster outright, and cluster 27 still took 46-48 of 128 draws (11 real), with
sig_clusters 0.375-0.45. So either L4 reads conditions too weakly in general, or the AR falls into the flat mode
whatever it is told. Low-entropy runs are the likeliest continuation once a few flat blocks are down, and cfg 3
sharpens towards the mode. The condition probe separates the two. *Expect*: a weak condition shows as cluster 27
falling and sig_hit rising with cfg. A mode trap shows as cluster 27 staying near 46 at every cfg, and moving only with
temperature, if at all.

*Next*:
* **The condition is weak.** Make it stronger in training: more condition dropout, so cfg has a real unconditional
  branch to push from; a loss term on the condition; and the retrieved vector's caption prior, which the L4 SIGC run's
  `ret` arm already measures.
* **It is a mode trap.** The fix is on the sampling side, against exposure bias: a correction pass (Gibbs or todo/204's
  moves) or a draw order that cannot settle into flat runs early, such as L4 in ANY order like L2's. More
  caption-following then would not lift coverage by itself.

### The lattice-soft hybrid, and a soft L4 (owner, 2026-11-15 08:10)

**The idea.** Nothing is drawn hard from the coarse layout alone. L2 starts with every cell hidden, so it has only
the 4 px layout. It then gives the cells a soft lean, coarse lattice first: the stride-8 points, then the points
between them, and so on. Every cell already placed is re-sharpened on each pass, and the pressure (tau) rises
pass by pass. When every cell has had one pass, a few more soft passes run over all of them. Only then does a gibbs
lattice pass commit each cell, drawn given soft neighbours on every side. L4 would end soft too, a nudged
suggestion of the composition rather than a committed one.

**What it fixes in the current samplers.** `soft` starts every cell from a uniform lean. Training never shows that:
soft cells there are always the model's own prediction. Hidden cells are a state training does show. The earlier
`hybrid` takes the soft draft's argmax, which is a hard commitment on every cell at once, and only then lets gibbs
sweeps repair it. Here the commit happens one lattice subset at a time, each subset drawn with everything else
still soft.

**Built (L2), swapped in at 08:07 before the ANY trainer imported it.**
* `SAMPLER=softlat` in `l2_ar.sample_any`. There are four coverage passes (lattice levels 0-3), then `EXTRA`
  (default 2) passes over every cell. Tau falls geometrically from 1 to `TAU_END` (default 0.3, so the soft phase
  never commits). Then come the gibbs lattice pass and `SWEEPS` sweeps.
* Cost is gibbs's forwards plus six: about 134 at SWEEPS 1, the same as `hybrid`.
* It needs no retraining, because the ANY model already trains on mixes of hidden, soft and hard cells.
* `l2_probe.py`'s HYBRID arm (queue48f, after the refine probe) now draws `softlat` as well, on the same seeds, and
  times it separately.
* CPU smoke test on a small net: allowed slots only, b never equal to a, outside cells (0, U).

*Expect*: softlat's run and 4 px-agreement stats sit at or nearer real than both `soft` and `hybrid`, with gibbs as
the bar. The likeliest failure is that tau 0.3 is still too uncommitted for the gibbs pass to read a consistent
outline, and then softlat equals plain gibbs. *Next*: if it wins, it becomes the ANY L2 default and TAU_END and EXTRA
are swept (inference only, minutes). If it ties gibbs, the soft phase buys nothing at this model's training and
gibbs stays.

**A soft L4: designed, not built.** It comes after the ANY decision for L4 (plan: ANY L2 must beat raster at equal
train time, then fork an ANY L4 from l4s2's weights).
* A raster AR L4 cannot hand over a meaningful soft map, because each block's distribution is conditioned on a
  prefix it has already sampled hard. A soft L4 needs ANY L4's soft rounds stopped at a moderate tau.
* L2 must then train on soft parents. That means an `e4` built as the expectation over palette embeddings (the same
  einsum as a soft cell), fed Gumbel-sharpened L4 logits at a random tau with the one-hot real mixed in.
* Caveat: a soft map holds per-block marginals. It can say "60% sky here" but not "the horizon is either high or
  low". A very soft L4 averages two compositions and hands the choice to L2, the stage that is 4x more expensive
  to run. So L4 should stop fairly sharp, and the tau it stops at is the knob to sweep.

### Snap: commit on confidence, and take it back (owner, 2026-11-15 08:20)

**The idea.** Run the same soft passes with rising pressure. When a cell's own probability for one value passes a
threshold (80%), the other cells see it as decided, shown hard. The cell itself is still re-read: it unsnaps if it
falls below the threshold, so it can be corrected once its neighbours decide. This is close to Mask-Predict's
commit-confident, re-mask-the-rest refinement, and to remasking samplers for masked diffusion (ReMDM). Neither of
our samplers did it: `softlat` keeps everything soft until the gibbs pass.

**Built: `SAMPLER=snap` in `l2_ar.sample_any`, the third arm of the probe's HYBRID step.**
* The coverage passes are softlat's. After them come `SNAP_EXTRA` (8) passes.
* A snapped cell's own output is read only in its own 2x2 quarter's pass, where it is shown soft to itself. A cell
  that sees its own hard value just copies it, and hard cells carry no loss in training. So each cell is re-read
  once every 4 passes, twice after coverage.
* The threshold reads the model's probability at temp, not the Gumbel-noised lean. Otherwise the tie-break noise
  would do the snapping.
* A snapped cell commits b as well, drawn given a. Training's hard cells always carry both, and a hard a with b = U
  would claim the cell is one colour.
* `SNAP` defaults to 0.8 and `UNSNAP` to the same value. Then the gibbs lattice pass and sweeps run as in softlat,
  so a snapped cell gets one last redraw.
* The probe prints the share snapped before the commit.
* CPU smoke test: with SNAP 0.001 every cell snaps and the draw stays valid. At 0.8 an untrained net snaps nothing,
  as it should.

**What can go wrong.**
* *Trusting a guess.* In training a hard cell is always the real value, so the model treats a snapped cell as
  truth. Even a calibrated 80% is wrong one time in five, and the neighbours build on it. The fix, if snap shows
  promise, is to train with a share of the hard cells drawn from the model instead of the data (scheduled sampling
  for this setting).
* *Flip-flop.* With UNSNAP = SNAP, a cell near 0.8 can toggle every quarter. The probe's snapped share shows whether
  that matters, and UNSNAP 0.7 is the hysteresis fix.
* *A learned threshold.* There is no gradient through the discrete commit, so learning it needs RL over the sampler.
  A sweep over 0.6-0.95 at inference costs minutes and answers the same question.

*Expect*: snap beats softlat if the decisions themselves are what the neighbours need, which is the owner's argument.
It ties softlat if a lean at tau 0.3 already carries most of that. *Next*: sweep SNAP and UNSNAP on the winner of
the three.

**Seed spread lost.** The EVAL_SEEDS run crashed at 08:12 because `hop`'s argument was both the batch slice and the
seed, and the offset broke the slice. The fix is `hop(b, cells, i, seed)`. It reruns at the next card gap (7 min).

**snapn: the threshold on the noised lean (owner's question, 08:40).** If the threshold reads only the noise-free
probability, a true tie (a dither, two equally likely shades) can sit at 50/50 and never snap. The tie-break then
falls to the final gibbs pass, and snap is no better than softlat. `SAMPLER=snapn` reads the threshold off the noised,
sharpened lean instead, with the Gumbel noise drawn once per cell and kept for the whole draw.
* The committed value, argmax(log p + g), is then an exact sample of p (the Gumbel-max trick).
* As tau falls, every cell's lean passes the threshold, so everything commits before the gibbs pass.
* Redrawing the noise each pass would snap a tied cell to a different value every time.

CPU smoke test on an untrained net (a near-uniform p, the tie case at its extreme): at 0.8, snap committed 0% and
snapn 57%; at 0.95, snapn committed 36%. The draws stayed valid. It is the fourth arm of the probe's HYBRID step, with
its snapped share printed. *Expect* on the trained model: snap's share is well short of 1 where scenes dither, and
snapn's is close to 1. Which one draws better says whether committing ties early helps the neighbours or only
hardens noise.

### Review of what is queued, and a gap for sampler suites (2026-11-15 09:00)

| step (queue48f order) | card time | what it decides | verdict |
|---|---|---|---|
| ANY L2 train, 11,447 s from the fork | 3.2 h | ANY vs raster at equal train time | running |
| probe: raster T 0.95/1.0, KEEP4 | ~5 min | token stats; does KEEP4 end the 2-4% parent contradictions | keep |
| probe: ANY gibbs ×2, soft ×2, refine from real | ~8 min | samplers on token stats; whether sweeps leave real stats in place | keep |
| probe: hybrid, softlat, snap, snapn | ~8 min | the owner's samplers, with snapped shares | keep |
| **gap48 (new)**: seed spread on raster eval5 | ~10 min | the suite's noise between draw sets; without it, no sampler difference is readable | add |
| **gap48**: suite for ANY softlat, snapn, snap, soft, gibbs (T 1.0, real layouts) | ~30 min | samplers on the goal's metrics, not token stats | add |
| **gap48**: gibbs forwards curve (64 / 16 passes, 0-2 sweeps), probe only | ~6 min | what a cheaper draw costs | add |
| L4 condition probe (4 cfg/T settings) | ~25 min | whether L4 reads its condition: decides the caption work | keep |
| L4 SIGC, CLUW strata, 72 h | days | the raster L4 arm, and the base an ANY L4 forks from | keep, but it will be split |

The ANY decision arrives *before* L4 starts, so the 72 h raster L4 is not run blind. If ANY wins at L2, an ANY L4 is
built while raster L4 trains and forked from l4s1 for an equal-time comparison, as planned.

`gap48.sh` runs from `l4_condprobe.py`, a python file the queue calls by name, so the running queue's shell was not
edited. The list is read when the slot starts, so it can still change.

Caveats on reading the probe:
* ANY had 3.2 h to learn a new task from raster weights, so a tie undersells it.
* The probe's token stats are not the goal's metrics, which is why the suite runs in gap48.
