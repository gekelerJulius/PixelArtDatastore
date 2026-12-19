# Training the index model against a varied critic set (2026-11-10)

Part of [the native palette-index model](../palette-index.md). **Not yet tested.** Run it when G2 or G4 draws real
texture under CE alone.

**Idea (owner, 2026-11-10).** Many critics that complement each other score the index model:
* the pixel critic, the prompt critics and the crop critics;
* SigLIP, on both its final vector and its patch features;
* DINO at several layers;
* possibly a JEPA-style encoder.

Can that train a small native model? Is a small model harder to game?

**What is known:**
* **Small is not enough.** The 2.7M renderer was gamed into speckle within 30 min of straight-through adversarial
  training (§ 14km). What protects a discrete model is two things together:
  * its smallest move is a whole pixel;
  * it learns from **verdicts** (policy gradient on its own draws), not from a critic's input gradient. The input
    gradient is the wall ([the-wall.md](../the-wall.md)): 86% of its energy is finer than 4x4.
* **Exact likelihoods make policy gradient exact** for a masked or AR index model (paradigm D, UniGRPO).
* **Policy gradient's ceiling is best-of-K.** On the renderer, best-of-8 bought SigLIP -0.008, because draws within
  one condition barely differed (spread 0.19 vs 1.40 between). Spread within a condition is the gate.
* **Refit the critics on a schedule, and hold one out.** DDO's refitted critic is the one that worked (moonshots M4).
  Frozen DINO and CLIP rewards did nothing. Hold DINO out of the reward as the judge, or the bench is the reward.

**G2s, the first run** (owner, 2026-11-10; `scratchpad/g2_index.py pg`, out `scratchpad/g2s/`). The question: can
semantic pressure alone teach the small model objects? G2's checkpoint, 45 min:
* the sampling: 4 draws for each of 8 training captions at 8 rounds, each coloured with its row's own palette;
* the reward: a frozen SigLIP2 image-text cosine, plus a live critic on SigLIP2 features refitted every step (real +
  caption vs draw + caption, and real + a wrong caption). Each term is z-scored within its caption's group, then
  the two are summed;
* the loss: the policy gradient in the token picks, plus G2's masked CE on real crops at weight 1 as the anchor;
* the judges: DINO and isolated pixels stay out of the reward. The log prints isolated pixels every 20 steps, so
  speckle hacking shows up while it runs.

Pass: R@1 / SigLIP up on G2 with DINO held. **Held** (2026-11-11): G2 ignores its caption and draws no layout, so
there is nothing for the verdicts to rank. If it fails, the next options are better
distillation from Iris ([semantics without Iris](semantics-without-iris.md)) or a stronger critic set (below).

**Cheap gates before a bigger run:**
1. **Verdicts carry across critics:** pick by SigLIP head + pixel, read DINO. On Iris: `scratchpad/bon_iris.py` on
   s25h's 4 seeds by `head_fakes_sduo4h2`'s r (2026-11-11, `scratchpad/iris_palsample/bon_iris.log`). **Does not
   carry.** Best of 4 against best of 1 (seed 0), 128 prompts:
   * R@1 +0.070 [+0.023, +0.117], so the head picks content;
   * SigLIP C2ST +0.047 [+0.003, +0.093] *worse*, and KID +0.004 [+0.002, +0.007] worse;
   * pixel -0.006 [-0.044, +0.032], inside zero;
   * DINO 0.900 [0.861, 0.935], against s25h's 0.888, so it does not move;
   * spread 0.94 of the reals' pairwise distance, so diversity holds.

   Seed 1 against seed 0 is the null, and every column of it is inside zero. On Iris the head's verdict buys
   objects and nothing on realism, because the texture tell is in every seed. So a policy gradient on that head
   alone cannot move DINO, and G2s keeps DINO out of its reward as the judge. Next: the same check on G2's draws.
2. **Within-prompt vs between-prompt spread** of the texture stats and the critic scores on G2's draws. Under about
   0.2 of between, policy gradient has nothing to choose from.
3. **Reward-hacking rate:** a short policy-gradient run on a frozen vs a refitted critic, with the held-out judge's
   AUC over time.
