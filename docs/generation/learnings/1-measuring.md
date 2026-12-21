# Learnings: measuring and judging

[index](../learnings.md) · next: [diagnosing](2-diagnosing.md)

- **1. Judge a metric against its real-vs-real floor at the bench's n, never against 0.5 or 0.** FD reads high at
  small n. At 128 reals the DINO floor read 7.9, and at the bench's 256 it reads 3.6-4.0 DINO and 1.2-1.4 CLIP.
  Against reals, reals read pixel AUC 0.43 and structure 0.59-0.64. A stage given each scene's own real inputs is
  compared with those same scenes, so its floor is 0: B on the real links read DINO 2.995, below real vs real.
  There, read the retrieval rank of the own scene. (This rule absorbs 32 and 43.)
  [where-we-stand](../where-we-stand.md),
  [8/09](../palette-index/coarse-to-fine/8-any-vs-raster/09-four-sided-pixels.md),
  [16](../palette-index/coarse-to-fine/8-any-vs-raster/16-region-b-and-dither.md)
- **2. Verify a comparison's inputs before reading it.** Check the checkpoint path and compare at a fixed T: T alone
  moves FD32 by about 3 (rule 14). Check a scheme on the full corpus too: copy-only rows were 0.4% of a sample and
  24% of the corpus. Check every draw knob's default against the deploy setting: `BDraw.merge` defaulted to off, and
  three days of reads ran B 1.1 DINO worse than deploy.
  [status 2026-11-15](../palette-index/status-2026-11-15.md),
  [34](../palette-index/coarse-to-fine/8-any-vs-raster/34-b-cooled-and-the-sampler-resweep.md)
- **3. A saturated metric cannot judge a stop or a stall.** AUC and the SigLIP linear probe saturate, and KID has no
  ceiling. Raw named_auc swings 0.60-0.90 between evals. [student-recipe-review](../student-recipe-review.md)
- **4. A bench must not hand over what it grades.** A suite given the real layout is circular, and a gate with an
  oracle input is not a gate. Report novelty, because the bench cannot tell generation from lookup.
  [moonshots](../moonshots.md), [palette-index](../palette-index.md)
- **35. One eval read is noise, so decide on 8 paired seeds (100-800).** One set of weights read DINO 12.875 and
  13.667 at two seeds, which is ±0.55 DINO and ±0.17 CLIP at 256 windows. One checkpoint redrawn on one seed moves
  DINO by up to 0.4, and two seeds gave a bound 5x too tight. A seed fixes the windows and the draws, so compare
  arms seed by seed (`chain_paired.py`). The cooled AR prior's -0.59 held on all six seeds, and padv1's two-seed
  loss was noise. Count a slow metric (held-out BCE) in the stall rule.
  [14](../palette-index/coarse-to-fine/8-any-vs-raster/14-a-to-720-and-the-tells.md),
  [25](../palette-index/coarse-to-fine/8-any-vs-raster/25-an-autoregressive-prior.md)
- **62. Judge an arm on seeds it was not picked on, and on every discriminator.** malis3 led hold1 by 0.37 DINO on
  its pick seeds and by 0.09±0.15 on 8, while struct, stroke and pixel AUC all rose, by 2-12 SE.
  [29](../palette-index/coarse-to-fine/8-any-vs-raster/29-options-for-a.md)
- **42. A set metric cannot see condition-following, so pair each draw with its own condition.** Rolling the captions
  one window on leaves the set of captions unchanged. So FD reads real and shuffled captions alike (9.83 against
  10.00 DINO), even for a model whose held loss the caption moves by 3.0 nats a cell. Score draw i against caption
  i and real i, minus the same against i−1.
  [18](../palette-index/coarse-to-fine/8-any-vs-raster/18-the-plan-read-and-the-scene-prior.md)
- **47. Check that a critic can see the error, and point one at every quantiser and every independent draw.** (This
  rule absorbs the second rule 42.)
  - DINOv3 FD moved by only 18% on a hue turn and 19% on greyscale, which are its own training augmentations. CLIP
    FD moved by 76% and 233%. Both saw colours swapped between regions (58%).
  - So judge a colour stage on CLIP FD and the colour stats, with DINO as a guard. stat_gap missed the hue turn
    (0.14).
  - The scene prior paints codebook centroids. The distance of an image's colours to the nearest code tells chain
    from real at AUC 0.996, and no suite critic read it.
  - B merges 1.5% of A's cuts (4% in the chain, against 0.02% real), and no eval read A through B.
  [16](../palette-index/coarse-to-fine/8-any-vs-raster/16-region-b-and-dither.md),
  [20](../palette-index/coarse-to-fine/8-any-vs-raster/20-train-deploy-audit.md)
- **24. Probe the features, not only their FD.** A linear probe on DINOv3 or CLIP features split 64 px draws from
  reals at 0.98 (real against real 0.53), while struct_auc read 0.63 and the 32-PC FDs kept falling. Split folds
  by scene when draws share conditions: a pixel CNN's 0.78 was scene identity, and it fell to 0.50 once folds
  were split. The eval's DINO and CLIP probes split them until 2026-12-10 and under-read the chain by
  0.04-0.05; a draw that copies its real read 0.23 (`*_probe_g` are paired).
  [6](../palette-index/coarse-to-fine/8-any-vs-raster/06-the-64-px-stage.md),
  [34](../palette-index/coarse-to-fine/8-any-vs-raster/34-b-cooled-and-the-sampler-resweep.md)
- **36. The probes still tell draws from reals at 16 px (DINO 0.875, CLIP 0.827).** So layout and colour composition
  are a tell of their own, not only pixel detail.
  [14](../palette-index/coarse-to-fine/8-any-vs-raster/14-a-to-720-and-the-tells.md)
- **46. Locate a chain's tell by painting out the later stage, with a pretrained probe and a real-vs-real null.** A
  critic trained from scratch on 256 pairs read A's links at 0.52 and would have passed them. The suite's DINO
  probe read the same links, each region painted one random colour, at 0.80 against a null of 0.47-0.56. A small
  critic at chance is no claim of parity without a positive control. To find the tell's scale, run two opposite
  cuts. Tile shuffles keep pixels and kill context, and pixelation keeps context and kills pixels. A's tell died
  under both, so it is pixel-level shape read in context.
  [19](../palette-index/coarse-to-fine/8-any-vs-raster/19-prior-palette-plan-cooling-and-a-s-regions.md)
- **31. A net that redraws pixels must pass the reals control first.** Swept real windows must stay near 0.5 against
  their originals. An infill net's Gibbs sweep split swept reals at 0.76-0.84, even at T 0.25.
  [8/09](../palette-index/coarse-to-fine/8-any-vs-raster/09-four-sided-pixels.md)
- **45. Check a new read's draws against the trainer's own saved draws before sweeping on it.** A read that calls a
  sampler directly can miss a setting the trainer passes. A's step count was 16 by default and 512 in every eval,
  and that gap drove a seven-arm bias sweep.
  [19](../palette-index/coarse-to-fine/8-any-vs-raster/19-prior-palette-plan-cooling-and-a-s-regions.md)
- **53. Judge a scene prior by the chain, never by its plans.** Held NLL (cool1), a plan critic (padv1) and the plan
  c2st (planb1) all missed what A makes of a plan. planb1 was closest to real on codes (0.54) and worst in the
  chain (9.0 DINO). Real plans retrieved by caption read 1 DINO worse than drawn ones, because what counts is fit
  to the window. [25](../palette-index/coarse-to-fine/8-any-vs-raster/25-an-autoregressive-prior.md)
- **72. Read a run's own evals on the deploy draw, on several seeds, guarded by the other critics.** grpo1-3's
  in-run evals drew with revise 0 while deploy used 0.3. Their curve said 30 min beat 120 min (6.33 against 7.52) and
  pixel AUC rose to 0.81. On the deploy draw and 8 seeds, update 29 tied hold1 (6.74 against 6.79), and pixel AUC fell
  to 0.66. `eval.guarded` reads 4 seeds, and best.pt moves only while pixel, stroke and struct AUC, link share and
  regions hold against step 0.
  [33](../palette-index/coarse-to-fine/8-any-vs-raster/33-on-policy-reads-and-the-coarse-code.md)
- **78. Read identity by retrieval, not by a realism probe.** A paired probe asks whether a draw can be told from its
  own real window, and reads a plausible scene of the wrong subject as close. The sheets at guidance 3 showed Kirby
  pink and the bluebird blue while the probes read worse. Retrieval reads it: rank each draw's SigLIP2 embedding
  among the bench's 256 captions (`subject_match.py --text`; the reals 94.5% top5) or real windows. It found the
  chain's largest loss where DINO saw none: A on real inputs keeps 64% of the reals' 94.5%, at DINO 3.72, the floor.
  [35](../palette-index/coarse-to-fine/8-any-vs-raster/35-caption-guidance-on-the-prior.md)
- **82. DINO can stall while the draws improve: judge a run's checkpoints on the sheets beside the real, with CLIP.**
  one3_s re-read on `EVAL_DRAW` swung between DINO 50.2 and 56.7 from 120 to 360 min with no trend, five times the
  1.2 one eval moves on the same weights. Over the same checkpoints CLIP fell every time (17.9 to 15.5), colour AUC
  fell from 0.80 to 0.67, and the sheets gained cohesive masses in the real's colours and figure-like shapes, which
  the owner saw first. [38](../palette-index/coarse-to-fine/8-any-vs-raster/38-one3-draws-and-its-start.md)
- **85. Tier the eval: held CE every few minutes, the draws hourly, slow or saturated critics only on a stall.**
  one3's eval took 8.2 min, and half of it was `pixel_auc`, a ConvNeXt trained five times a set that read 0.99+ on
  every eval, plus online checks for its weights. Without it and without the duplicate taste-HI set, the hourly
  eval takes about 4 min (4.7% of train time). Held CE every 10 train-min costs seconds, and the expensive reads run
  as re-reads when the hourly metrics stall (owner 2026-12-11).
  [39](../palette-index/coarse-to-fine/8-any-vs-raster/39-the-plan-pyramid.md)
- **86. Bound what the condition says about a token with a fitted classifier, and set the model's head beside it.**
  A 50-neighbour vote under add-0.5 smoothing over 1026 classes read the 1 x 1 plan code at 5.69 nats; the smoothing
  alone caps it near 2.4. An MLP from the same image vector read 3.42 (top-5 0.52), from the caption 5.16, while
  one3_pyr3's head sat at 5.77: 2.35 nats of head, not of data. Then re-fit a linear head on the frozen trunk's
  feature, on the same rows: there it read 4.08 against the head's own 5.70, as good as an MLP on the raw vector
  (4.20). The trunk carried the code. Neither more rows to the head (front 0.25: 5.72 to ~5.15, then flat) nor 5x its
  LR closed the rest; the gap the re-fit shows is not reached by training the head harder. At 32 codes (one3_pyr6)
  the head matched the re-fit (1.35 against 1.37 nats): the codebook, not the head's training, set the gap.
  [39](../palette-index/coarse-to-fine/8-any-vs-raster/39-the-plan-pyramid.md)
- **88. While held CE falls, train on through a draw slide.** one3_pyr5 drew its best in its first hour (cap DINO
  29.9, plan_agree 8 .72), then the draws slid four evals running (cap DINO 35.1, plan_agree .66, lone1 up) while
  every held CE kept falling (pixels 0.1769 to 0.1705). Teacher-forced CE does not see the drawn plan disagree with
  itself, so the slide is real; but a better predictor also compounds fewer errors, and the draws may recover. Owner
  2026-12-12: stop only for a strong reason (pyr5 stopped for the 32-code top level, not for the slide).
  [39](../palette-index/coarse-to-fine/8-any-vs-raster/39-the-plan-pyramid.md)
- **90. Before re-weighting the easy pixels, read their share of the loss.** one3_pyr6 at 1020 (`one3_flat.py`):
  clear and flat pixels were 77% of the held pixel weight and 13% of the loss (detail CE 0.786 against 0.03-0.06).
  CE already moves the pressure to what is not yet learned; re-weight only if detail CE stalls while the rest falls.
  [40](../palette-index/coarse-to-fine/8-any-vs-raster/40-commitment-noise-and-the-coarse-code.md)
- **97. A conditioned run can learn its condition while every held CE and FD is flat: read the paired follow.**
  The words model's run3 ended its 6 train-h, decay tail included, with held pixel, palette and plan CE and DINO
  FD32 level with run2's end. Paired by row on 256 bench captions, its free draw's follow top5 rose .078 to .137
  [+.012, +.109], and the caption's pull on the palette (slot 1: −0.248 to −0.382 nats) and on the first plan step
  (−1.32 to −1.61) kept growing. Held CE averages over every mask state, most of them rich in context the caption
  cannot add to; follow and the caption-minus-none gain read the condition alone. Don't call a conditioned run
  done on its losses. [todo 222](../../../todo/222-every-word-into-the-model/01-the-runs.md)
- **99. A hole redraw must spread its own passes over the hole.** draw() counts the given tokens in its schedule, so
  under the eval's 32 steps at ps 2 a hole of 8 or 16 px (under 2% of a 128 x 128 image) is committed in the last
  pass or two, all at once. Read that way, run4's fills cut the real's shapes into 1.20x (8 px) and 1.44x (16 px) the
  regions. An eb arm (steps 64) spreads the hole's own entropy over its passes, and paired on 16 rows it fills an
  8 px hole with 0.85x the real's regions: −0.59 [−0.83, −0.36] in log ratio against the eval sampler. Given real
  context the model does not fragment (at 16 px, 0.57x: the cold 0.6 fill merges detail), so a one-pass fill reads the
  sampler, not the model. [todo
  222](../../../todo/222-every-word-into-the-model/02-the-plateau.md)
