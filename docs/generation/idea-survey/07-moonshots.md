# Moonshots: the problem as research, not engineering

[index](../idea-survey.md) · previous: [gates and order](06-gates-and-order.md) · next: [hypotheses and the tests that
split them](08-hypotheses-and-tests.md)

Parts 2-6 tune the chain we have. This part asks why the chain fails and bets on the answer. Each moonshot is meant
to close most of A's 3.8 DINO, not to shave 0.3. The odds are low, so each one opens with a cheap test that can kill
it (part 8).

## The thesis these bets share

Four measured facts:

* **The scale of the tell.** A's tell is pixel-level shape read in context, and A matches its plan above 8 px
  (learning 46).
* **Where it appears.** The error is invisible to every one-step test and appears only across the draw (learning
  60).
* **What fails.** Parallel commits break the link relation (learning 21). A raster AR meets its own exposure
  (learning 30, arl1).
* **Where the critic stops.** The critics know the answer, but their gradients sit below 4x4 and point nowhere
  (learning 16).

The common reading: **A must sample a large amount of correlated local-shape entropy, and every sampler errs in
proportion to how much of it there is and how far its correlations reach.** Masked and AR samplers alike compound
small errors in their conditionals into wrong shapes. There are three ways out, and each moonshot takes one of them:

1. **Move the entropy.** Let a stage that samples it well carry it: continuous geometry, programs, or the AR scene
   prior with larger tokens. A is then left near-deterministic, and a near-deterministic conditional cannot
   compound.
2. **Give A a memory of real shapes.** Supply local shape from real windows, not from a smooth parametric guess.
3. **Close the loop where training states are draw states.** An AR trained on its own improved draws learns on the
   states its draw visits. A masked model trained on random masks never does. This is why RAFT and refit could not
   work on hold1, and why the same idea can work on an AR.

## M1. Put the layout in continuous space, and make A a pixeliser

**Bet.** Continuous generators and critic gradients work on smooth outputs (learning 57). Discrete A works when its
condition pins the answer down. So generate a smooth full-resolution 64x64 guide continuously, and train A to
pixelise it exactly.

* The guide is **a soft colour image**, the real window under a degradation: upscale, blur at a random sigma,
  sub-pixel jitter and colour noise. Cascaded diffusion's conditioning augmentation
  ([2106.15282](https://arxiv.org/abs/2106.15282)) closes the gap between the degraded reals A trains on and the
  generated guides it draws from.
* **The guide generator** is a small pixel-space diffusion model at 64x64, conditioned on the plan and palette. It
  is mature technology, and blur is allowed, because only A has to be exact.
* **A becomes conditional and near-deterministic.** It decides the staircase, not where the boundary goes. Kopf and
  Lischinski depixelise; this is the inverse, learned.

**Why it might close the gap.** It measures a different quantity from learning 28. A finer plan code there gave a
raster head more layout, and its pixels stayed flat. Here the guide fixes each boundary's position to about a pixel,
which is the information learning 46 says A gets wrong.

**What kills it.** The oracle (part 8, T3): A conditioned on degraded *real* windows. If A + B on that oracle stays
above about 4.5 DINO, the bits are not in the guide. **Odds** 15%. **Cost** 2-3 weeks. It adds a stage, so it needs
the owner's heads-up.

## M2. Borrow the layout from a large pretrained generator (M1 with a bought guide)

**Bet.** Large models (Qwen-Image-2.1 is on llama-swap, FLUX.2 klein is listed in [the target](../the-target.md))
compose scenes far better than anything trained here. They fail at the grid, the palette and the staircases, which
is exactly the half that M1's pixeliser does. So the guide comes from the big model, and the pixeliser and B make it
pixel art.

* **Training pairs.** Push real pixel art through the big model's img2img at low strength (SDEdit,
  [2108.01073](https://arxiv.org/abs/2108.01073)). That gives guides that look like the model's output and come with
  an exact real partition as the target (learning 13: train on what the sampler sees).
* **Prior work.** Learned pixelisers exist (Deep Unsupervised Pixelization, SIGGRAPH Asia 2018; Make Your Own
  Sprites, SIGGRAPH Asia 2022). None of them outputs a valid partition with a learned palette stage after it, which
  is what A and B are.

**The catch.** It changes what the project is: the generator then depends on a pretrained model. [The
target](../the-target.md) keeps that route open, but it is the owner's call. **Odds** 20% for sheets that look
better than the chain's. DINO FD is not comparable here, because the content distribution moves. **Cost** 1-2
weeks after M1's pixeliser exists.

## M3. Efros-Leung as A: a 1999 non-parametric baseline, then kNN-LM

**Bet.** Efros and Leung (ICCV 1999) is a raster AR with no parameters. Each pixel is drawn from the real pixels
whose causal neighbourhoods match the drawn one best. Every local shape it draws is a real local shape, which is
the tell. kNN-LM ([1911.00172](https://arxiv.org/abs/1911.00172)) is the same idea grafted onto a neural AR:
p = λ p_kNN + (1 − λ) p_AR, with keys taken from the AR's hidden state at each real token.

**Adapted.** A datastore holds arl's hidden states at the tokens of a few thousand real windows, compressed with
FAISS IVF-PQ: 8M keys in about 0.5 GB. At draw time the AR's own state retrieves the nearest real contexts. A
drifting prefix lands near real prefixes whose continuation is real. Whether that pulls the draw back toward the
data is the open hypothesis, and nobody has tested kNN-LM against exposure.

**Tests, both CPU or card minutes.** First, pure Efros-Leung on the link tokens given the plan, with no network. If
a 1999 algorithm reads near arl1 (15.6), the AR has learned little beyond lookup. Second, kNN-LM with λ swept over
{0.25, 0.5} on arl1b: held-real NLL, then the draws' DINO. **Odds** 25% that kNN-LM beats its base AR by 2 or more
DINO. It stacks with I1 and with M8.

## M4. Neural WFC: the AR scene prior draws partition motifs under an exact adjacency mask

**Bet.** The AR scene prior works over 256 cells (part 25). WaveFunctionCollapse gets local validity for free: it
only places patterns that occur in the data, and only next to neighbours they agree with. Put the two together:

* **Tokens.** The prior's 16x16 cells draw a 4x4 partition motif each. The top 4,096 cover 76%, and a vocabulary
  of about 32k plus an escape token should cover more than 95% (to measure).
* **The mask.** A motif is allowed only where its left and top pixel rows agree with the drawn neighbours: the links
  across the shared edge, and the implied equalities. That is I1's logic lifted to cells, and WFC's adjacency rule
  computed exactly.
* **What is left for A.** A fills the escape cells, with everything around them known: a tiny, well-conditioned
  inpainting.

**Why.** The entropy moves into the stage that samples it well, and each token is a whole local shape. A turn or a
lone diagonal is then a vocabulary choice, not four links agreeing by chance. This is way out 1 at full strength.

**What kills it.** Coverage (T6): if 32k motifs and an escape still leave more than 10% of cells to A, or if
escapes cluster on the very edges the critics read, the motifs miss the tell. **Odds** 20%. **Cost** 1-2 weeks.
I6 and I23 are its first steps.

## M5. CoopNets for a discrete A: the critic as an energy, the AR as its amortised sampler

**Bet.** The critic knows (AUC 0.93). Cooperative learning of a descriptor and a generator (Xie et al., CoopNets,
[1609.09408](https://arxiv.org/abs/1609.09408); the generative ConvNet [1602.03264](https://arxiv.org/abs/1602.03264);
FRAME, Zhu, Wu and Mumford 1998) is the principled loop for this case:

* an energy (the critic) is trained against MCMC samples;
* the MCMC starts from a generator;
* the generator is trained on the MCMC's refined samples.

The generator's errors are what the MCMC refines away, and so they are what it learns from. This is expert
iteration (Anthony et al., [1705.08439](https://arxiv.org/abs/1705.08439)) with an energy in place of a search tree.

**Adapted, discretely.** The target is arl2(x)·exp(D(x)/β), where D is the critic's logit on the painted window.
Two MCMC moves leave it invariant with no likelihood estimate:

* **Suffix resample.** Redraw everything after a random raster point from arl2. Its acceptance is
  min(1, exp(ΔD/β)), because the proposal is the prior's own conditional.
* **A region move.** A Swendsen-Wang merge or split (I13), with its proposal ratio.

The AR then trains by maximum likelihood on the chains' states. For an AR that is training on the states its draw
visits (way out 3). The critic refits on fresh chain states each round, and β and a KL brake hold the loop (learning
57).

**Why it is not best-of-k again.** Selection gave -0.83 once and stopped there. This loop compounds: each round's
generator starts closer, and each round's critic is sharper. **Draw time** stays the plain AR. MCMC is used only in
training, so it is not a draw-time correction. **Odds** 15% that it compounds over three rounds. **Cost** 1 week
after arl2. It is I15 made principled.

## M6. One style per image: a global convention token

**Bet.** Pixel art is made under image-wide conventions: outlined or not, line weight, anti-aliasing clusters or
none, dithering or flat shading, and the step of the shading ramp. A sampler with limited context mixes them, which
is CoDD's "San York" in pixels. Learning 33 found that A regresses to the mean detail level, which is mixing seen
from one side.

**Test (T4).** Train a small style encoder on 16x16 link patches by contrast: two patches of one *image* are
positives, patches of other images are negatives. Read the spread of style embeddings within a window for reals
and for hold1 and arl1 draws, at matched plans. If the draws' spread is well above the reals', conventions are being
mixed.

**Fix.** The scene prior draws a discrete style code first, ahead of the palette, because cooling shrinks what comes
later (learning 54). The codes are VQ codes of a whole-image style embedding. A and B are conditioned on the code.
**Odds** 25% that T4 shows mixing, and 50% that the fix pays if it does. **Cost** 3-4 days.

## M7. The artist's line rules as the missing statistic

**Bet.** Pixel artists follow written rules for lines: no doubles (an L-corner on a 1-px line), runs that are
regular along a slope (2-2-2-1-2-2-2, never 3-1-2-1), and deliberate clusters instead of lone pixels. A's measured
tells are the symptoms of breaking them: turns drawn 18% too rarely, too many lone diagonal joins. Learning 60's
13x13 statistics are averages over windows. Run regularity along a boundary is a sequence statistic, which none of
them reads.

**Test (T5, CPU).** Trace the boundary chains of real windows and of drawn ones. Read the run-length sequences
along each chain: the regularity of the run pattern (the entropy of successive run differences), the double count,
and the count of slope breaks. If the draws differ from reals by more than the real-vs-real noise, this is the tell
in a nameable form.

**Uses.** As a reward term in I14 and I15, measured on the draws. As the evaluation that M1 and M4 must pass. As
the rasterisation target of M8. **Odds** 35% that T5 separates draws from reals. A fix ships through another idea.

## M8. Vector first, then an artist rasteriser (way out 1, geometric)

**Bet.** Pixel art behaves like smooth outlines rasterised by a human rasteriser that follows M7's rules.

* **The forward direction is a tool.** Depixelise the corpus with Kopf-Lischinski; Inkscape's Trace Pixel Art is
  libdepixelize. That gives closed curves with fills.
* **The generator works on the curves.** A continuous diffusion over curves (control points and fills) uses the
  shape priors that vector generators have (IconShop, OmniSVG, part 5), and critic gradients become usable.
* **Back to pixels.** A learned rasteriser trained on (depixelised curve, real pixels) pairs goes back exactly.
  Given the curve it has little entropy left, so it cannot compound.

**What kills it.** The round trip (T7): real window, to curves, through the learned rasteriser, back to pixels. If
that costs more than about 1 DINO, the vector space loses the tell. **Odds** 10%. **Cost** 3+ weeks. It is the
farthest of the bets, and the one that could make the most of the critics.

## M9. A pixel-art agent with tools (SPIRAL, PixelBench, DreamCoder)

**Bet.** Draw the way an artist does, with pencil, line, fill and stamp actions on a canvas. Each action is a whole
structure, and every line is clean by construction.

* **Sources.** SPIRAL ([1804.01118](https://arxiv.org/abs/1804.01118)) trained a painting agent with a
  discriminator's verdict as its reward, which is learning 17's rule. PixelBench
  ([2611.20628](https://arxiv.org/abs/2611.20628)) has agents draw pixel art through code tools. DreamCoder
  ([2006.08381](https://arxiv.org/abs/2006.08381)) and Ellis et al. ([1707.09627](https://arxiv.org/abs/1707.09627))
  learn program libraries from images.
* **Adapted.** First decompile the corpus into tool programs: a greedy search over a small DSL, with the rare
  left-overs as single pencil pixels. Then clone that behaviour with an AR over actions, conditioned on the plan,
  and finish with the critic's verdict as an RL reward.

**What kills it.** The MDL test (T8): code length of real windows against hold1's draws under the DSL. If reals are
not much shorter, the DSL does not encode the tell. **Odds** 10%. **Cost** 3+ weeks.

## M10. Exposure for the masked A: train hold1 on its own trajectories with a whole-window loss (Self Forcing)

**Bet.** Self Forcing ([2506.08009](https://arxiv.org/abs/2506.08009)) cured exposure in AR video by rolling out
during training and putting a distribution-matching loss on the whole output. hold1 carries a continuous soft map
through its draw, so a rollout can keep a gradient path. Relax each commit with straight-through Gumbel and truncate
the gradient to the last few steps, as Self Forcing does. The whole-window loss is then a DDO-style ratio on the
final map against hold1-ref, not a critic gradient (learning 16).

**Status.** It is the gradient twin of I14. Try it only if I14 shows that training on visited states pays but is
too slow or too noisy. **Odds** 10%.

## Ruled down after the reasoning

* **Copula diffusion (DCD [2410.01949](https://arxiv.org/abs/2410.01949), CoDD
  [2603.00045](https://arxiv.org/abs/2603.00045)).** These fix the factorisation *within* a step, using an AR as the
  copula, and they look made for hold1 plus arl. But hold1 at 2048 steps ties 512 (learning 56), and more steps is
  what shrinks the within-step error. So factorisation at convergence is not A's limit. Keep it only for speed.
* **RAE in DINO space.** [The sprite model](../sprite-model.md) already argues against it: it cannot place pixels
  exactly. As a guide it is M1 with a coarser condition, and learning 46 says A already matches the coarse layout.
