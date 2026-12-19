# 210. Critic-tilted draws: best-of-k by a verdict, then RL on it

* **Status quo** - The chain (A hold1, B coolb1, revise 0.3) reads DINO about 5.9 on real plans. Changes to A's
  training all tied (steps, width, loss, revision losses), because its per-link loss is calibrated and blind to what
  the judges catch: region shapes and where specks sit. pick1's RGB critic (held AUC 0.926, bench 0.905) picked the
  best of 8 draws: DINO tied (5.78 / 5.79), stat_gap 0.252 to 0.145, colour AUC 0.658 to 0.610, struct 0.624 to 0.593.
  [Part 26](../docs/generation/palette-index/coarse-to-fine/8-any-vs-raster/26-where-a-s-gap-is.md). pick2 ([part
  28](../docs/generation/palette-index/coarse-to-fine/8-any-vs-raster/28-which-critic-ranks.md)), one seed: the RGB
  critic fit longer (0.934) picks DINO 5.51 to 5.19, CLIP 2.67 to 2.28; a links-only critic picks DINO 6.55
  (worse); the DINO oracle reads 4.31. pick9 (2026-12-10, deploy chain B T 0.3, revise 0.1, seed 100): the critic
  reaches bench AUC 0.80; its pick moves the paired probes 0.807 / 0.863 to 0.803 / 0.871, the oracle to 0.782 /
  0.857. Selection buys no per-window gain; writing picks in never held (owner). Closed.
  [Part 34](../docs/generation/palette-index/coarse-to-fine/8-any-vs-raster/34-b-cooled-and-the-sampler-resweep.md).
* **Improvement** - The chain's draws tilted by a real-or-drawn verdict toward the data. Yardstick: the deploy read on
  four seeds against hold1's, DINO FD at least 0.5 better (selection) or 0.2 better (a fine-tune), CLIP FD, struct
  AUC and stat_gap no worse. pixel AUC shares the critic's kind and is not a yardstick here.
* **Code ready** - selection yes: `probes/palette/critic_pick.py` (VIEW rgb / links, REAL_LINKS, a DINO-nearest
  oracle, cached draws). DDO: train.py's `ddo` knobs (2026-11-25). DUO on B and the RL fine-tune are not written.
* **Time** - a selection read is 60-80 card-min (20 for B alone); an RL fork is a few hours of code and 2-3 card-hours.

The critic only ranks, so it should be as strong as it can be (owner 2026-11-24); weakness matters only against its
gradient (learnings 16, 19). Its features stay outside the judges' (learning 18). Ranked arms:

Part 27 reviews every past adversarial attempt and what carries over. The three that worked (DDO round 1, DUO on Iris,
DUO sduo4) had a brake on the step, a critic that kept learning, and no free pixel. B fits that (one colour per
region); A's free binary links are the G10 speckle case. Ranked arms:

1. **Which model the verdict sees.** pick2 done: only the RGB critic's verdict gains. pick4 (seed 1) holds it:
   DINO -0.41, CLIP -0.42 over two seeds; the oracle -1.4. pick56: a critic on 2x the draws (AUC +0.01-0.02) picks no
   better: settled at -0.4. pick3
   done: B alone on real links is hard to tell (AUC 0.69), so the gap is A's.
2. **DDO on B.** ddo_b1 (2048-draw pool, tau 0.1): chain on 4 seeds DINO -0.15, CLIP -0.20, every judge better, free
   at deploy; the pool was learned by 60 min. ddo_b2 (6144 draws): DINO -0.34, CLIP -0.22 on 4 seeds,
   all better: the deploy B. ddo_b3 (round 2 on ddo_b2's own pool) failed: B-alone DINO 1.97 to 2.22 by 30 min, so
   its best.pt is ddo_b2: DDO on B is spent at round 1. Seed 0 caveat: hold1's seed-0 links differ in every read
   (6 reads), seeds 100-300 repeat; on those three paired seeds ddo_b2 is DINO -0.27, CLIP -0.29 against coolb1, and
   the gate baseline was 5.87 (3 seeds), not 5.59. Cause: A's region ids from the unseeded global RNG; draw_a seeds
   it now, gates read seeds 100-400 against base2 (docs/generation/evaluation.md). Was: one round, fixed pool, LR 1e-5.
   No
   outside critic to game, and
   B's moves are whole regions. Gate: colour AUC, stat_gap and pixel AUC under coolb1's with DINO held, then the
   deploy chain on 4 seeds.
3. **ddo_a1: DDO on A**, the same pool, A's RP 3 rates, LR 1e-5; stop on speckle (lone, stroke). Gate: DINO 0.2
   better on 4 seeds.
   ddo_a1 (tau 0.01, batch 16) failed: d_fake saturated at -18 within 20 min (the 2048-draw pool is seen 40 times
   in 30 min), and at 30 min DINO read 7.72 against 5.33, link share 0.711 under the real 0.722. ddo_a2 at tau 0.1
   failed the same way (DINO 8.31 against 5.74, link share 0.713, lone up): DDO on A is closed.
4. **DUO-style pathwise into B**, parked (pick3 found little gap in B): the softmax's expected Oklab per region, a pixel
   critic plus SigLIP2 heads (never DINO / CLIP), R1, a critic floor, LR 1e-5.
5. **RL fine-tune of A on the RGB verdict**, if the RGB pick holds on a second seed (the links verdict lost,
   part 28): logit or rank reward, positive half only (G10's negative half speckles), KL to hold1.
6. **DPO on the cached best and worst of 8**, A or B: exact with an exact likelihood; its pairs are in pick2's cache.
7. **Best-of-k at deploy** as a product choice: 8x A's draw time. Owner's call (speed).
8. Later: prior RL by the chain's image critic (padv1's blind critic fixed); FUDGE on partial draws; draft particles
   (207 arm 4). Not carried: pathwise into A's soft maps (the wall), projected GAN on DINO / CLIP (the judges'
   space), a frozen online critic (ADT).
