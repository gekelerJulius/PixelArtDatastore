# What the generator work has learned

The rules the runs have taught, one line each here. Each part gives every rule's numbers and the link to where it
was measured. Read this before you plan, run, judge or review a generator, and open the part before you lean on a
rule. A plan that breaks a rule names the new evidence that overturns it. The evidence, day by day, is in
[learnings/by-day.md](learnings/by-day.md).
[weakness-review/learnings.md](../../.claude/skills/weakness-review/learnings.md)
says how to add a rule.

Numbers are stable, because other docs cite them. A merged rule keeps one number, and the absorbed numbers point to
it: 5 → 34, 9 → 51, 20 → 25, 23 → 39, 29 → 30, 32 and 43 → 1, 37 → 6 and 34, 38 → 40, 58 → 17. The duplicated numbers
were split: the second 20 (draw steps) → 56, the first 21 (picking examples) → 63, the second 42 (a critic's blind
spots) → 47.

## [Measuring and judging](learnings/1-measuring.md)

- **1.** Judge a metric against its real-vs-real floor at the bench's n; a reconstruction's floor is 0.
- **2.** Verify a comparison's inputs (checkpoint, fixed T, full corpus) before reading it.
- **3.** A saturated metric cannot judge a stop or a stall.
- **4.** A bench must not hand over what it grades.
- **35.** One eval read is noise: decide on 8 paired seeds (100-800).
- **62.** Judge an arm on seeds it was not picked on, and on every discriminator.
- **72.** Read a run's own evals on the deploy draw, on several seeds, guarded by the other critics.
- **42.** A set metric cannot see condition-following: pair each draw with its own condition.
- **47.** Check that a critic can see the error, and point one at every quantiser and independent draw.
- **24.** Probe the features, not only their FD, and split the probe's folds by scene.
- **36.** The probes still tell draws from reals at 16 px: layout and colour composition are a tell of their own.
- **46.** Locate a chain's tell by painting out the later stage, with a pretrained probe and a real-vs-real null.
- **31.** A net that redraws pixels must pass the reals control first.
- **45.** Check a new read's draws against the trainer's own saved draws before sweeping on it.
- **53.** Judge a scene prior by the chain, never by its plans.
- **78.** Read identity by retrieval among the bench's captions, not by a realism probe.
- **82.** DINO can stall while the draws improve: read a run's checkpoints on the sheets beside the real, with CLIP.
- **85.** Tier the eval: held CE every few minutes, the draws hourly, slow or saturated critics only on a stall.
- **86.** Bound what the condition says about a token with a fitted classifier, and set the model's head beside it.
- **88.** While held CE falls, train on through a draw slide; stop only for a strong reason.
- **90.** Before re-weighting the easy pixels, read their share of the loss: CE already favours the hard ones.
- **97.** A conditioned run can learn its condition while held CE and FD are flat: read the paired follow.
- **99.** A hole redraw must spread its own passes over the hole: the schedule counts the given tokens.

## [Diagnosing a gap](learnings/2-diagnosing.md)

- **6.** Feed each stage the real input before you redesign the chain or blame the stage upstream.
- **34.** A repair or a finish hides an error: score with and without it, and track the rate it fixes.
- **7.** Check that a condition is read (and paired right) before you tune anything that relies on it.
- **8.** Count each stage's card share and steps before you blame its design.
- **10.** A short run's tie does not rule out capacity, data or a text encoder: objects and caption following come
  last.
- **33.** Bin a generator's error by the content's detail before you blame capacity.
- **39.** Read the oracle gap, and ladder against an oracle stage, before choosing a fix.
- **51.** Matching a statistic is not matching the image: run an input as an oracle first, and a tie ends it.
- **52.** Read the deploy chain, not only the stage.
- **96.** Re-run the oracle ladder when the condition or its ruler changes: the words model loses its caption in the
  palette.
- **25.** Held-out CE does not show a free-running draw's errors.
- **100.** A plateau that survives a decay to 0, with the batch near its critical size, is the net's.
- **60.** A's remaining error is invisible to every one-step test, and shows only across the draw.
- **68.** Redraw real holes of growing size: the smallest one the judge catches is the scale of the error.
- **69.** A lost arm is a clue, not a verdict: list why it could have lost with the idea right before dropping it.
- **71.** Before adding range to a net, check the reach it has and whether it fails given real context.
- **75.** After a large change downstream, re-judge the upstream knobs: a win may have been paying for it.
- **27.** Audit each loss term's gradient on a shared trunk; a CE trend across resumes is not evidence.

## [Designing and training a stage](learnings/3-designing.md)

- **11.** A factorised per-cell output cannot draw a layout.
- **12.** A regression target draws the conditional mean: use distribution losses or discrete tokens.
- **79.** Look at the training windows as the trainer cuts them, and design from what deploy gives.
- **13.** Train on what the sampler will see.
- **48.** Read a self-conditioning input as the sampler feeds it, and train on that.
- **55.** A self-conditioning map should carry the model's doubt, not one guess.
- **15.** Train a condition on what deploy can give; an own-vector condition is a read-back.
- **41.** Draw jointly what a later stage reads together.
- **63.** Never pick training examples on their target without weighting the pick back.
- **22.** Corrupt what an AR reads, not what it predicts, at about the data's own noise rate.
- **26.** Scheduled sampling with real targets teaches the model to distrust its context.
- **28.** A finer plan does not cure a raster head's flat draws.
- **30.** Flatness is exposure; a causal critic's tilt cures it at draw time, but a matched rate is not sufficient.
- **50.** Cool the LR before you chase a sampling bias; end every flat-LR run with a decay tail.
- **61.** A loss weight that depends on the true label moves a sampler's rates: measure its push before training.
- **64.** Measure a fix's premise on saved draws, with the reals as the floor, before building it.
- **65.** An AR's relation errors compound and also start at row one: its output space must not express them, globally.
- **66.** Before generating in a new representation, round-trip the reals through it and judge the copies.
- **67.** A's error is how it draws, not what it knows: an oracle layout guide moves DINO, not the pixel critic.
- **84.** A rarely hidden token learns from rows, not loss weight; read its head on the EMA weights.
- **89.** Make the first commitment one the condition can name: a small top codebook, detail added below it.
- **91.** Keep a caption part whose subject is unverified: what it gets right outweighs what it gets wrong.
- **93.** Weight a caption's tags by rarity: generic tags drown the one that names the image.
- **98.** A contrastive caption term buys the likelihood it targets, not the draws: judge it on the paired follow.

## [Sampling and the draw](learnings/4-sampling.md)

- **14.** Judge at T 1.0, sweep only close calls, and cool by part, not by stage (B's colours: rule 74).
- **44.** When no temperature matches two statistics at once, stop sweeping and train.
- **54.** In an AR draw, put what cooling would shrink before what you cool.
- **21.** Parallel draws of a relation break its logic.
- **40.** Judge a sampler change on the metric the critics read, at the stage where the error is made.
- **49.** Let a masked model revise its committed tokens in place, by its own disagreement, at draw time only.
- **56.** Before you buy draw time, check that the sampler is what fails, and tune each stage's steps on its own.
- **70.** A self-conditioned draw's map is an iterative solver: the first few percent of commits fix the layout.
- **73.** A one-pass guess cannot choose what to revise, and block redraws in drawn context cost.
- **74.** Cool a stage whose inputs settle its answer, since its spread is model error; guard the colour statistics.
- **76.** A masked model commits in an order it was trained on.
- **77.** Caption guidance pays to the knee and overshoots past it; weight the parts alike, and read identity too.
- **80.** Before tuning a masked draw's start, complete from a few real tokens: a layout no schedule supplies.
- **81.** Settle the palette before the pixels, and read lone1 beside the clear share.
- **83.** Don't cool a code group whose empty class is its biggest: an unsure cell turns empty.
- **87.** Don't revise a many-class group by a fixed probability cut: the one empty class absorbs the redraws.
- **92.** Read a carried self-conditioning map against carry off at equal steps: here it cost at every count.
- **94.** Spend a masked draw's passes where its context is thin, not by entropy; a dependence head has little to win.
- **95.** A masked model's own draw compounds its doubt over the first half and keeps pixels it later rejects.

## [Critics and rewards](learnings/5-critics.md)

- **16.** A critic's input gradient is not a direction toward the data.
- **17.** Use a critic's verdict, not its gradient, and rank with the strongest whole-image critic.
- **18.** Keep the judges out of the reward's feature space.
- **19.** Live critics above 0.8 freeze, and the generator never catches them.
- **57.** Train against a critic only with a brake, a critic that keeps learning, and no free pixel.
- **59.** DDO is the adversarial form that fits a categorical model with whole-region outputs.
