# A pixel model that sees four sides (2026-11-18, evening)

previous: [What the pixel head sees](08-the-head-s-view.md) · [index](../8-any-vs-raster.md)
next: [The MDM part by part](10-mdm-architecture-and-deploy.md)

**Exit 3 closes (`infill.py`, queue118).** At T 0.25 the sweep is gentler, changing 7.6% of a draw's pixels and
7.0% of a real's. It still fails the control. On 512 pairs the draws read clip_probe 0.960 and dino_probe 0.980,
with 0.728 of the reals' row changes. The swept reals split from their originals at 0.764 / 0.804, with 0.782 of
the row changes, so the infill net flattens reals as well. T 0.5 could not change the verdict and was not run. A
net that redraws pixels is its own sampler, and its edge conditionals are not the data's.

**The FD floor at the bench's n (`fd_floor.py`, queue119).** Three disjoint sets of 256 real training windows (exit
2's dump), each scored against the 256 bench reals by the eval's own suite:

| set | dino_fd32 | clip_fd32 | struct_auc | stat_gap | lone1 |
|---|---|---|---|---|---|
| 0 | 3.55 | 1.21 | 0.498 | 0.114 | 0.0545 |
| 1 | 3.73 | 1.35 | 0.526 | 0.168 | 0.0565 |
| 2 | 4.01 | 1.30 | 0.511 | 0.205 | 0.0607 |

The earlier floor, 7.9, was measured on 128 reals, and FD is biased upward at small n. At n 256 the floor is about
3.8 DINO and 1.3 CLIP. The raster chain's oracle arm (real plans, 9.07 / 3.31) is therefore 5.3 DINO FD and 2.0
CLIP FD above real-against-real, not 1-2. Its prior arm (10.03 / 4.12) is 6.2 and 2.8 above. The gap that FD reads
is large and matches what the probes say.

**What the step back concluded.** Every fix inside the raster likelihood model traded flat draws against speckled
ones: a finer plan, critic tilts, an editor, infill sweeps. Each pixel is decided seeing only its top and left,
and the tell sits at outlines within 8-16 px. The owner's direction: one model that starts coarse and becomes
more decided per pixel over many steps, where the intermediate states carry the colour changes and the outlines.

The earlier coarse-to-fine attempts taught four things:

- Factorised parallel sampling of adjacent pixels speckles (rule 11), so a step commits few pixels, spread apart.
- Pooled colour maps carry no lines or semantics, while the DINO plan does carry the semantics.
- G9's fine hop from real 2 px maps reached DINO 0.652, so the last hop to pixels works.
- A random or Halton order with a linear schedule already works for the plan prior.

**The build: masked discrete diffusion over pixels (`mdm.py`, queue120, out `scratchpad/mdm1`).** It is one
bidirectional net trained MaskGIT/MDLM-style.

- **Masking.** A U(0, 1) share of each window's inside pixels is hidden, with CE on the hidden ones.
- **Input.** The visible pixels' Oklab, the inside mask and a known mask, on the s64b data with mirror augmentation.
- **Trunk.** Full-resolution dilated convs, 2x2 patches into an 8-layer transformer at D 384 with the DINO plan code
  added per 4x4 block, then full-resolution convs again. The plan is dropped 10% of the time.
- **Head.** Infill's: each colour the window uses is scored from its Oklab and from which known neighbours share it.
- **Training.** 15.9M parameters, batch 32 (8.8 GiB at 64 did not fit beside the judges), AdamW 3e-4, bf16, EMA
  0.999, 0.2 s a step at 100% of the card.
- **Draw.** All inside pixels start hidden. Over 256 steps a linear share is committed in a random order per window,
  at T 1, from the real palette's colours. Early steps see little, so the coarse structure comes first by construction.

**Evals** run at 30 train-min, then hourly, for 4 train-hours, and draw the 256 bench scenes twice. The plan arm
uses real plans and compares with the raster oracle arm (9.07 / 3.31 / struct 0.622). The noplan arm drops the
plan. Each arm reports dino_fd32, clip_fd32, struct_auc, stat_gap, lone1 and the probes.

**The gate is lenient, per the owner.** Speckle may start above the reals' lone1 (0.055) if it falls with train
time, and the plan arm's FD should head into the raster's band and on toward the 3.8 / 1.3 floor. If it passes, the
next steps are a hierarchy (first whether a pixel is an edge, then its exact colour) and ReMDM re-masking, so
committed pixels can be revised. If FD stalls above the raster's band, the finding is that four-sided context
alone does not buy the tell, and the next suspect is the head's candidate view.

**After the 60-min eval** (plan arm 41.0 / 11.7, struct 0.925, stat_gap 0.92, lone1 0.108), held-out CE fell at
every mask rate while lone1 stayed flat, so the next lever looked like the sampler. The sweep on best.pt after the
run, with no retraining:

- **Confidence order (MaskGIT).** In the earlier coarse-to-fine attempts it made flat regions, because the surest
  pixels are the ones that continue a flat region. It is cheap, so it is tested again. Training hides pixels iid,
  while this order leaves the edges hidden until last, a set the net never trained on. If it cuts speckle but
  flattens, structured masks in training are the fix (weak point 2).
- **Low T early, rising to 1**, then **T 0.7 throughout**, then **512 steps**.
- **Training continues while the evals improve (owner).** The run stops at TRAIN_S 4 h, and `mdm.py` resumes from
  `last.pt`, so it is relaunched with a larger TRAIN_S while the plan arm's FD is still falling. The sweep and the
  weak points below wait until it stalls.
- **ReMDM re-masking is noted for later, not built.** It is the step if no sampler and no fix below brings lone1
  down, because it lets a committed pixel be revised.

## Weak points to test if the model stalls

Each names the part of the net, what would show it, and the fix. The first three cost nothing to measure and run in
the sampler sweep.

1. **The loss under-trains the late steps.** CE is the mean over hidden pixels, subsampled to 8192 a batch, so a
   window contributes in proportion to its hidden share. The near-complete states (rate below 0.1), where the last
   pixels and the speckle are decided, get about a tenth of the gradient pixels the half-hidden ones get. MDLM's
   ELBO weights by 1/t, the other way. *Shows as:* lone pixels committed late in the draw, and CE at 10% hidden
   falling slower than at 50%. *Test:* record each pixel's commit step and bin lone1 by it. *Fix:* weight by 1/rate,
   or an equal pixel count per window.
2. **Train and draw orders differ for any non-random sampler.** The net only saw iid masks. *Shows as:* confidence
   order flattens again. *Fix:* train a share of batches on structured masks (edges hidden, blocks hidden).
3. **Miscalibration.** If the sampler commits few pixels a step, spread apart (rule 11), exact conditionals give
   exact samples, so a calibrated net cannot speckle. Speckle then means the probabilities are wrong. *Test:*
   reliability by mask rate on held-out windows, and CE split into edge and flat pixels. *Fix:* depends on where
   it is wrong. It points at 1 or 4.
4. **The full-res path is thin.** The transformer works on 2x2 patches at D 384. One-pixel outlines and dithering
   are carried only by the convs at W 96, with a view of about 17 px after the trunk, and by the head's 8
   neighbour-equality flags. Colours beyond the 8 neighbours reach the head only as blended Oklab, not as identity.
   *Shows as:* edge-pixel CE stalls while flat CE falls, and lines break. *Fix:* W 192, more full-res convs, or
   equality flags at radius 2.
5. **The head is shallow.** A candidate's score is an MLP on (pixel feature + candidate feature), a sum, so the
   interaction between context and colour is one hidden layer. *Shows as:* the right region with the wrong shade,
   so stat_gap and colour stats lag while struct falls. *Fix:* a wider head, or attention from candidates to the
   pixel's 5x5 known neighbours.
6. **The no-plan path gets 10% of the batches.** It is the arm a real generator needs, and the gap (49.7 against
   41.0) may be data, not capacity. *Fix:* 30% dropout, or a plan prior (the raster chain has one).
7. **Undertraining, not capacity.** At 0.2 s a step and batch 32, 4 hours is about 2.3M windows, under one pass of
   the 2.6M pool. *Shows as:* every metric still falling at the end. *Fix:* train longer before changing the net.
8. **Irrevocable commits.** An early mistake stays, and later pixels fit around it. ReMDM above.
