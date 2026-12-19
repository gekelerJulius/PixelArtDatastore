# Ideas for A, the chain and the AR A: a survey (2026-11-28)

A research pass, made with no compute (owner, 2026-11-28: no card and no CPU jobs until told). Nothing here is
measured. Each idea names its source, how it maps onto A, B or the chain, the learnings it respects or must
overturn, its cheapest gate, and a rough cost and odds. The odds are guesses, given so that the ideas can be ranked.
Read [learnings](learnings.md) first. The state this starts from is [part
29](palette-index/coarse-to-fine/8-any-vs-raster/29-options-for-a.md)
(what is spent on A) and [part 31](palette-index/coarse-to-fine/8-any-vs-raster/31-an-autoregressive-a.md) (arl1).

## The short version

1. **arl1 is not part 29's option 6 as written.** Option 6 was a partition AR, which "always draws a valid
   partition". arl1 draws four raw link bits a pixel and masks only the links that do not exist. Real links are an
   equality relation (`nets.alinks`: same colour), so a real token never joins one neighbour while cutting another
   neighbour that it is joined to. arl1 can draw both. A valid-partition output space, used in training and in the
   draw alike, is the first thing to try on the AR, and a CPU count on arl1's saved draws gates it.
   [Part 2](idea-survey/02-the-ar-a.md).
2. **Whole-draw RL is the one training route on A that nobody has tried.** DDO and RAFT both learn on
   teacher-forced masks, and learning 60 says A's error shows only across its own draw. GRPO, as in Mask-GRPO,
   learns on the states the draw actually visited. The literature now has it working on masked image generators.
   [Part 4](idea-survey/04-training-on-whole-draws.md).
3. **Autoguidance on hold1 has never been run.** It costs no training if a weaker A with the same inputs exists.
   [Part 3](idea-survey/03-the-masked-a.md).
4. **DDO fits an AR better than a masked model.** An AR's likelihood ratio is exact over the whole window, so the
   failure of DDO on A (a one-step ratio that does not bind the draw) does not carry over.
   [Part 2](idea-survey/02-the-ar-a.md).
5. **Three free reads come before any of these**: arl1 under the merging B, arl1's likelihood of hold1's draws
   against reals, and arl1's contradiction count. [Part 6](idea-survey/06-gates-and-order.md).
6. **The moonshots share one thesis.** A has to sample a lot of correlated local-shape entropy, and every sampler
   compounds the small errors in its conditionals. The bets move that entropy (continuous guides, motif tokens,
   curves), give A a memory of real shapes (kNN-LM, Efros-Leung), or train an AR on its own MCMC-improved draws
   (CoopNets). Nine cheap tests split the hypotheses before anything is built. [Part 7](idea-survey/07-moonshots.md),
   [part 8](idea-survey/08-hypotheses-and-tests.md).

## Parts

1. [What the record rules out, and what each idea must respect](idea-survey/01-what-the-record-rules-out.md)
2. [The AR A (arl1): what to fix, and what an AR makes possible](idea-survey/02-the-ar-a.md)
3. [The masked A (hold1): guidance, energies and samplers](idea-survey/03-the-masked-a.md)
4. [Training on whole draws: GRPO, SCST, RTB and on-policy distillation](idea-survey/04-training-on-whole-draws.md)
5. [New representations for A: scales, boundaries, merges and continuous maps](idea-survey/05-new-representations.md)
6. [Gates and order: what to run first, and the ranked table](idea-survey/06-gates-and-order.md)
7. [Moonshots: the problem as research, not engineering](idea-survey/07-moonshots.md)
8. [Hypotheses and the tests that split them](idea-survey/08-hypotheses-and-tests.md)
9. [The gap, audited: what a better plan, a tuned A and more capacity can buy
   (2026-12-06)](idea-survey/09-the-gap-audited-2026-12-06.md)
