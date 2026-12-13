# The AR A (arl1): what to fix, and what an AR makes possible

[index](../idea-survey.md) · previous: [what the record rules out](01-what-the-record-rules-out.md) · next: [the
masked A](03-the-masked-a.md)

At 240 train-min, arl1 reads DINO 15.6 at T 1.0 and 10.7 at T 0.9, against hold1's 5.79 ([part
31](../palette-index/coarse-to-fine/8-any-vs-raster/31-an-autoregressive-a.md)). Every marginal matches real: each
kind's join share, the run lengths, and no drift down the raster. The sheets show fragmented, noisy regions. Its
DINO went 17.9, 15.5, 15.6 over 120-240 min, so it has flattened. More train time alone is unlikely to close a
factor of 2.7 (learning 10).

## I1. A valid-partition output space (arl2), as part 29's option 6 specified

**What.** At pixel p, the backward neighbours are L, U, UL and UR. Four of the pairs among them are adjacent, and
their links are already drawn: L–U (L's up-right bit), L–UL (L's up bit), UL–U (U's left bit) and U–UR (UR's left
bit). A real token's joined set S always satisfies two things:

* if a and b are joined, then a ∈ S exactly when b ∈ S;
* if a and b are cut, they are not both in S.

That gives a 16 x 16 lookup from the four known bits to the allowed classes. `arlink.allowed` already masks the
classes that would set the bit of a missing link. This adds the relation's own logic to the same mask, in `loss`
and in `draw`. The exact form also tracks two more things through a union-find over the drawn prefix:

* L–UR and UL–UR, which can be joined through a longer path;
* merges of two prefix regions that already touch across a cut.

**Why.** Real tokens always pass the mask, so the trained likelihood is unchanged apart from renormalisation. The
model just cannot spend mass on states no window has. Learning 21 measured 17-23% of hold1's cuts inside joined
regions before revision. B reads connected components, so an inconsistent cut is silently dropped or merges two
regions. Either way it gives the kind of noisy, wrong-sized region the sheets show.

**Owner rule.** This is a change to the output space, applied identically in training and the draw, like the
existing validity mask. It is not a decode of A's draws, which the owner has ruled out (the mutex watershed). Part
29 listed option 6 as "always a valid partition", so this builds what was approved. It still gets a heads-up,
because it changes what the AR can say.

**Gate (CPU, minutes; when allowed).** Count the tokens in arl1's saved draws (`scratchpad/arl1/read_t/*`) that
break the local rule, and the cuts inside joined components. Real is 0. Above about 2% of tokens, or with most
fragments bordering a violation, I1 is likely to pay. Near 0, the fragmentation is something else: skip to I3.

**Cost.** About 1 h of code: a 16-row table in `arlink.allowed`, a knob `arch.valid_part` off in every recipe, and
the exact union-find form only in the draw. Then a 2-4 h fork from arl1b's last.pt. **Odds** 40% for a large gain
on arl1 (DINO under 10), 10% to reach hold1.

## I2. arl1 read with the merging B (free)

arl1's evals use coolb1. bmshare1 was built to merge an over-cut A's pieces, and it won on hold1 (part 29). arl1's
fault is fragmentation, which is that B's job. **Gate:** one 4-seed read of arl1b's last.pt with bmshare1. **Odds**
60% that it gains, 5% that it gets near hold1. It also says how much of arl1's gap is over-splitting and how much is
noise.

## I3. min-p and top-p truncation (free)

T 0.9 bought 5 DINO and broke the link share (0.815 against 0.722). Cooling moves every statistic along one curve
(learning 44). Truncation (min-p 0.05, as the writer model's card uses) removes tail tokens without sharpening the
head. If the noise is a scatter of rare bad tokens, min-p should cut it at a near-real link share. **Gate:** min-p
0.02, 0.05 and 0.1 at T 1 on seed 0, then 4 seeds for the best. **Odds** 30% for -2 DINO or more at a link share
within 0.01. Either way it is a diagnostic of where the noise is.

## I4. Bitwise self-correction, adapted (Infinity, [2412.04431](https://arxiv.org/abs/2412.04431))

**Source.** Infinity flips a U(0, p) share of a scale's bits, then re-quantises, so the next scale's targets are the
residual that corrects the error. In their ablation, random flips alone did nothing (FID 9.76 to 9.69), and the
re-quantised targets took it to 3.48.

**Adapted.** Corrupt the real *index map*, not the link bits, with edits that look like a drawer's errors: merge a
small region into a neighbour, recolour a pixel to its neighbour's colour, or split a region along a short straight
cut. Recompute every token from the corrupted map. Read tokens come from the corrupted map, and targets are the
link bits a pixel's true colour gives against its corrupted neighbours. Context and targets then always form a
valid partition. That is the re-quantisation half, which learning 26's swap lacked: its targets were inconsistent
with what the model read.

**Rules.** Learning 22 (corrupt reads) supports this. Learning 26 warns that real targets under swapped reads teach
distrust; here the targets agree with the reads. Set the rate near the data's own noise (learning 22: 0.15 went
too flat). **Gate:** a 1 h fork from arl1b (or arl2) at U(0, 0.03) edits a window. **Odds** 25%.

## I5. A causal critic's tilt, then distilled (learning 30 for an AR)

**What.** Learning 30's raster head was cured at draw time by p·exp(D) from a causal pixel critic. Part 26 held a
FUDGE-style tilt for later. For the AR, a value head predicts D after each of the 16 candidate tokens, so the tilt
costs one extra head, not 16 passes. Train it on prefixes of real windows and of arl draws.

**Draw time.** A sampler tilt is not best-of-k, but it is a draw-time change, so it is the owner's call. As a fix,
distil it: train the AR on its own tilted draws (I8, or the GRPO of [part 4](04-training-on-whole-draws.md)).
**Gate:** the tilt read alone, 4 seeds. **Odds** 35% that the tilt pays, and half of that survives distillation.

## I6. Next-cell AR: a global model over cells, a local one inside (xAR, MegaByte)

**Source.** xAR ([2502.20388](https://arxiv.org/abs/2502.20388)) found next-cell prediction best, with cells of
about 8x8 tokens and noisy-context training against exposure bias. MegaByte (Yu et al. 2023) splits a long sequence
into a global model over patches and a small local model inside each.

**Adapted.** A global causal transformer over the 256 plan cells (4x4 px) reads every earlier cell's links and the
plan. That is the shape of the AR scene prior, which works here (part 25). A small local AR draws a cell's 16
pixels' tokens, with the I1 mask. The global sequence is 256 long, not 4096, so exposure has 16x fewer steps to
compound over. The same budget buys a wider global model. **Cost** 1-2 days. **Odds** 25%. Try it only if I1-I4
leave arl worse than hold1 but improving.

## I7. A draft-conditioned AR: hold1's draft as non-causal context

**What.** hold1 sees the whole window but commits in parallel. arl1 commits in strict sequence but sees no future.
An AR that reads a full draft of the window as extra non-causal context gets lookahead: the region layout from the
draft, and exact sequential local decisions from itself.

**Training.** Without copying the draft: use hold1's one-step soft map of the real window at a high hidden share
(90-99%), which is blurry and as calibrated as hold1 is (learning 60). Use the map, not a draw (learning 55: carry
doubt).

**Draw.** hold1 at 512 steps, then the AR. **Rules:** learning 31, so the reals control comes first. It is a new
stage, not a repair of hold1's output; it gets a heads-up, since the chain grows a stage. **Odds** 20%, **cost** 1
day.

## I8. DDO on the AR, once it is close (DDO, Zheng et al. 2025)

DDO failed on hold1 because its ratio is the per-window mean of a one-step masked loss, a teacher-forced quantity
that the draw does not obey (learning 59, ddo_a3). For an AR the log-ratio log p_θ(x) − log p_ref(x) is exact
over the whole window: the same chain of conditionals the draw samples. The DDO paper itself fine-tuned an AR
(VAR), not only a diffusion model. The free-cell risk remains (one token is cheap to move), so keep learning 57's
brake: a tenth of the LR, the pool refreshed each round, tau 0.1 not 0.01. **Gate:** a 30-min round, as ddo_b2.
**When:** only after arl reads within about 1.5 DINO of hold1, since DDO polished B but never closed a large gap.
**Odds** 40% for -0.3 or more on an AR within reach.
