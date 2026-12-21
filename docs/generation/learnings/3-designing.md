# Learnings: designing and training a stage

[index](../learnings.md) · previous: [diagnosing](2-diagnosing.md) · next: [sampling](4-sampling.md)

- **11. A factorised per-cell output cannot draw a layout.** Independent per-cell sampling moves only the marginals,
  which gives speckle or nothing. Layouts need sequential commits.
  [5](../palette-index/coarse-to-fine/5-l4-and-l2.md)
- **12. A regression target draws the conditional mean.** For pixel art that means ramps, which the snap turns into
  grain. Use distribution losses or discrete tokens. [where-we-stand](../where-we-stand.md)
- **13. Train on what the sampler will see.** SD3's shift trained only 0.05% of its steps where pixels are placed.
  Training on the sampler's own states (CLEAN, DDO, STEP) moved SigLIP first.
  [where-we-stand](../where-we-stand.md)
- **48. Read a self-conditioning input as the sampler feeds it, and train on that.** A's soft map is trained as one
  first guess, but sampled as a 512-step recurrent chain, and the chain is what makes A good. The map carried
  between steps read 6.5 DINO FD, re-guessed fresh each step as in training 15.0, and off 18.6. So most of the
  gain is the chain, and matching the sampler to training would have thrown it away. The chain is depth of iteration
  on the current commits, not history: dropped once, the map rebuilds to the same layout (rule 70).
  [21](../palette-index/coarse-to-fine/8-any-vs-raster/21-a-s-carried-soft-map.md)
- **55. A self-conditioning map should carry the model's doubt, not one guess.** Feeding A a sampled map cost 12 DINO,
  and a fork trained on that map still read 2.7 worse than the averaged one. The average is how a link's
  neighbours learn what is still open. Fix overcommitment in what gets committed, not by sharpening what is read.
  [24](../palette-index/coarse-to-fine/8-any-vs-raster/24-detail-and-belief.md)
- **15. Train a condition on what deploy can give; an own-vector condition is a read-back.** L4 given its own image
  vector collapsed into one cluster. Trained on its own vector and drawn with a retrieved one, it tied no
  condition on FD32 and lost variety. Deploy has words, not an image, so an image vector needs a prior that
  samples it. A caption read off the image is a read-back too: one3's window rows (80% of rows) get a noun bag off
  their own vector, pairwise cos .957 against the composed captions' .675, and top-1 retrieval .19 against .49; the
  kinds separate at AUC .87. [status 2026-11-15](../palette-index/status-2026-11-15.md),
  [42](../palette-index/coarse-to-fine/8-any-vs-raster/42-what-could-still-stop-pyr13.md)
- **41. Draw jointly what a later stage reads together.** A plan drawn without the window's palette and count cost B
  2.6-4.2 DINO FD, and a real plan of another window cost as much (10.9 against 8.2). The loss was the pairing,
  not the plan's statistics. Test a stage's input with a retrieval control before you tune its sampler.
  [18](../palette-index/coarse-to-fine/8-any-vs-raster/18-the-plan-read-and-the-scene-prior.md)
- **63. Never pick training examples on their target without weighting the pick back.** Favouring blocks whose
  answer has several colours, at 4x and unweighted, biases the head toward colour changes. Weight each pick back
  by its real inclusion rate: without replacement, a 4x weight picked them only 3.4x. (This was the first rule
  21.) [5](../palette-index/coarse-to-fine/8-any-vs-raster/05-pixel-model-fixes.md)
- **22. Corrupt what an AR reads, not what it predicts, at about the data's own noise rate.** Teacher forced on clean
  neighbours, the pixel head learned to continue its own stray pixels: lone1 doubled every 3-5k steps to 0.252
  (reals 0.044) while held-out CE fell. Swapping a U(0, 0.15) share of the read pixels, with clean targets, took
  lone1 to 0.0034 in an hour, which is too flat.
  [5](../palette-index/coarse-to-fine/8-any-vs-raster/05-pixel-model-fixes.md)
- **26. Scheduled sampling with real targets teaches the model to distrust its context.** With half the read blocks
  swapped for its own guesses and the targets real, it fixed the row statistic it aimed at and lost every critic
  (struct 0.68 to 0.78-0.86, dino_fd32 11.9 to 14.5).
  [7](../palette-index/coarse-to-fine/8-any-vs-raster/07-exposure-bias.md)
- **28. A finer plan does not cure a raster head's flat draws.** A real DINO code for every 2x2 cell moved dino_fd32
  from 10.2 to 9.0 and left the probes at 0.93 / 0.98. Below a real top half, the draws still kept only 0.70-0.90
  of the reals' row changes. Fix the pixel choice, not the layout.
  [8](../palette-index/coarse-to-fine/8-any-vs-raster/08-the-head-s-view.md)
- **30. A raster head's flatness is exposure, and a causal pixel critic's tilt p·exp(D) cures it at draw time, but a
  matched change rate is necessary, not sufficient.** The tilt took row changes from 0.84 to 1.01 of the reals'.
  The stats and struct improved, and the feature probes did not follow. Yet deleting only 2% of a real window's
  row changes took the DINO probe to 0.69, and 15% took it to 0.97. So match the change rates to within about
  2% before you blame semantics. (This rule absorbs 29.)
  [8](../palette-index/coarse-to-fine/8-any-vs-raster/08-the-head-s-view.md)
- **50. Cool the LR before you chase a sampling bias.** A's excess joins (link share 0.733 against the real 0.722)
  survived width, revision, split thresholds and a flip loss. A linear cooldown from a flat constant-LR run removed
  them and gained 0.52 DINO on four seeds. The best drawer was 60% of the way through it, with the LR at a third,
  and the end over-split. The scene priors gained nothing from a cooldown.
  [23](../palette-index/coarse-to-fine/8-any-vs-raster/23-width-and-revision.md) The one model G1 showed it again:
  a 12,000-step linear decay after 360 flat minutes moved DINO from 27.9 to 24.9 and CLIP from 8.2 to 6.7, so flat
  runs now end with a tail. [38](../palette-index/coarse-to-fine/8-any-vs-raster/38-one3-draws-and-its-start.md)
  one3_pyr13's 900-min tail from 2700 to 3600 train-min did the same for its uncaptioned draws (DINO 27.6 to
  24.5), but left the captioned draws and caption following where they were: a tail sharpens what the model knows,
  and it does not teach what the condition never told it.
  [42](../palette-index/coarse-to-fine/8-any-vs-raster/42-what-could-still-stop-pyr13.md)
- **61. A loss weight that depends on the true label moves a sampler's rates, so measure its push before training.**
  MALIS with equal join and cut halves cut half of A's links within 30 min (link share 0.503, DINO 27.6). The sum
  of w(p - y) over hidden links on the calibrated net reads the push in a minute on the CPU
  (`probes/palette/malis_bias.py`): +0.215 for that run, against +0.0002 for plain BCE.
  [29](../palette-index/coarse-to-fine/8-any-vs-raster/29-options-for-a.md)
- **64. Measure a fix's premise on saved draws, with the reals as the floor, before building it.** Two of four premises
  an hour of CPU could read were null or the wrong way round. Draws' 4x4 partition motifs sit on the real support:
  their never-seen share is within ±0.02 of the reals', a bound of 17% of the real rate (11.8%). hold1's boundaries
  are more regular than real ones (run-difference entropy 1.54-1.80 against 2.13), so a line-rule reward would push
  it the wrong way. An exact 4x4 motif vocabulary would need an escape path for about a fifth of the cells.
  [08](../idea-survey/08-hypotheses-and-tests.md)
- **65. An AR's relation errors both compound and start at the first row, so its output space must not express
  them.** arl1's bad cuts (a cut between pixels its own joins connect; reals 0) rise from 4.2 to 15.5 per 1,000
  links down the window. A real prefix removes about 60% of the deep rows' excess (ratio 0.37, CI 0.14-0.93), and
  the first drawn row still errs like a fresh draw's top rows. 95% of its bits sit on the 51% of tokens at
  boundaries, and inside regions its entropy is 3x its NLL. Neither data nor sampling fixes both halves; a
  valid-partition output does, and it has to be global. A rule among a pixel's four drawn neighbours would forbid
  0-40 of arl1's tokens against 5.8k-34k bad cuts: they close through longer paths.
  [08](../idea-survey/08-hypotheses-and-tests.md)
- **66. Before generating in a new representation, round-trip the reals through it and judge the copies.** The floor
  is 0, because each copy is judged against its own scene. Smoothing the regions' boundaries until one-pixel stairs
  go (sigma 0.8) changed 5.6% of pixels, removed two thirds of the lone pixels and cost 1.0 DINO, with the pixel
  critic at 0.77. A generator in that space starts that far behind. [08](../idea-survey/08-hypotheses-and-tests.md)
- **67. A's error is how it draws, not what it knows.** Given the real window itself, blurred at sigma 1, A+B
  moved DINO from 5.80 to 4.83 over 8 paired seeds and left the pixel critic in place (+0.011 +- 0.014). A
  condition that carries the layout, from a big model or anywhere else, buys layout and not pixel art.
  [08](../idea-survey/08-hypotheses-and-tests.md)
- **79. Look at the training windows as the trainer cuts them, and design from what deploy gives.** s64b's windows
  (2026-12-10): 76% were 64 px crops of images that fit whole on a 128 canvas, 43% of the non-scene rows were
  transparent images put on a key colour that covers 0.67 of their pixels (about a quarter of all training
  pixels), and 12% had a caption, while deploy has only the prompt. Each stage had trained on this for weeks
  without a look. [37](../palette-index/coarse-to-fine/8-any-vs-raster/37-the-basics-task-data-model-loss.md)
- **84. A rarely hidden token learns from rows, not loss weight; read its head on the EMA weights.** one3_pyr's 1 x 1
  code was hidden in about 2 rows a batch. Adam takes a step of about the LR whatever the gradient's size, so the
  raw head chased each batch: the training log read 6.93 nats (chance) at step 3000, while the EMA weights' held CE
  read 6.43 at the same time and 5.29-5.9 by 215 min. A loss weight rescales a gradient that Adam normalises away;
  give the token more rows. [39](../palette-index/coarse-to-fine/8-any-vs-raster/39-the-plan-pyramid.md)
- **89. Make the first commitment one the condition can name; add detail below it.** one3_pyr5's 1 x 1 plan code
  chose from 1024 and read ~5.15 nats against a caption MLP's 5.16 (about 174 live choices): the first draw was
  nearly random and the drawn pyramid disagreed with itself (plan_agree 1 .21-.33). Re-tapered to 32 / 64 / 256 /
  512 codes (one3_pyr6), front1 fell to 1.27-1.34 within an hour and the sheet drew the lineage's first layouts (sky
  over grass, in place). The cost is detail: 32 codes carry at most 5 bits, so the caption carries the subject. Add
  detail below the easy choice (finer levels, or residual codes at the same scale), not in it. Small has a floor:
  size the top by how much of the caption it carries, not by how easy it is to guess. That rose from 0.57 nats at 8
  codes to 0.98 at 32 and 1.15 at 64, while top-5 fell from .93 to .56.
  [39](../palette-index/coarse-to-fine/8-any-vs-raster/39-the-plan-pyramid.md),
  [40](../palette-index/coarse-to-fine/8-any-vs-raster/40-commitment-noise-and-the-coarse-code.md)
- **91. Keep a caption part whose subject is unverified.** florence2 descriptions that `agrees_any` rejected
  (wrong franchise or subject) still lift text to image retrieval from .303 to .547 top-1 on their rows; vouched ones
  go .447 to .831. They still get colours, layout, pose and objects right, which tags cannot say. Weight 0.5 keeps
  most of the gain if named subjects ever suffer.
  [41](../palette-index/coarse-to-fine/8-any-vs-raster/41-captions-and-the-carried-map.md)
- **93. Weight a caption's tags by rarity.** Twelve noun-head tags averaged put "hair, shirt, eye" on equal terms with
  the noun that names the image: tags-only top-1 .121, idf-weighted .204; the whole mix .432 to .468 with idf tags
  and parts weighted title 1, view .3, desc 1.5, tags 1, author .5.
  [41](../palette-index/coarse-to-fine/8-any-vs-raster/41-captions-and-the-carried-map.md)
- **98. A contrastive caption term buys the likelihood it targets, not the draws: judge it on the paired follow.**
  run5's front-only terms (plan margin 1.5, palette 0.5) cut held front1 CE 1.425 to 1.375 and plan CE 1.008 to
  .995 in 360 train-min. Follow top5 (.160 to .137) and DINO FD32 (29.8 to 30.9) did not move past their noise, held
  palette CE rose .009, and the caption's pull on palette slot 0 stayed at −0.33. [todo
  222](../../../todo/222-every-word-into-the-model/02-the-plateau.md)
