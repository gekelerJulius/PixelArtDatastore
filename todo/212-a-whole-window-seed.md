# 212. A whole-window seed for A: training shapes the layout choice the carried map makes on its own

* **Status quo** - The deploy A is hold1. Its draws read 6.79 DINO and pixel AUC 0.738 on the non-deploy B
  (`bmshare1/best.pt`, todo/211's reads). The hole test has hold1's 4-16 px holes at chance, and its 32 px holes caught
  at C2ST 0.521, under-cut by 9%. So A's error is the layout it settles on over half a window, not its local drawing.
  * The carried soft map is worth about 12 DINO (part 21), and it decides the layout ahead of the commits (soft2: 88%
    of the final values at 6% committed).
  * Training only ever shows A its first guess. So nothing shapes *which* layout that map settles on
    ([idea-survey 09](../docs/generation/idea-survey/09-the-gap-audited-2026-12-06.md); map_anatomy: part 32).
* **Improvement** - Give A the choice as an input that training does shape: a seed z of 32 numbers for the whole window
  (owner, 2026-12-06: coarse, one for the image).
  * **In training:** a small encoder reads the real window's links and gives z's posterior (a VAE), and A reads z as a
    global token. Its KL to N(0, I) is free up to 0.5 nats a dimension (16 nats, about 23 bits) and charged at 100x the
    ELBO's scale above that, so the budget works as a cap.
  * **At draw:** z ~ N(0, I), fixed for the whole draw.
  * **Why the last seed failed:** samp1 (part 24) gave every link its own noise, which breaks ties at the link scale
    where A is already right (confetti). And that noise was unrelated to the real window, so training could only
    teach A to obey it. This seed is coarse and is fitted to the real layout.
  * **Reads,** on the same B and revise 0.3:
    * the prior seed on 8 seeds against hold1's 6.79 / 0.738;
    * the encoder's seed (`a.z=post`, a seed that knows the real layout: the ceiling);
    * a zero seed.
  * **Rules:**
    * The prior seed beats hold1 by 0.3 DINO or more: run a no-seed control fork for the same 2 h (extra training
      alone could be the gain), then a cooldown.
    * post is well ahead of prior: the seed carries layout, but prior seeds land off the encoder's distribution (a
      prior hole). Next: a looser cap, or a learned prior.
    * post is no better than zero: A ignores the seed (posterior collapse). Next: more free bits, or a seed fed only
      at high hide rates.
    * Both of these failure reads come from the in-run KL log: about 16 nats means the cap is in use, about 0 means
      the seed is ignored.
* **Code ready** - yes (2026-12-06).
  * `arch.zdim`, `LinkNet.encode` and the seed's zero-start token `zin`; a fork is hold1's function (checked on CPU:
    same draws).
  * `train.zfree`, `train.zkl`, with the KL logged every 200 steps.
  * `ADraw.z` = prior | post | zero.
  * Test: `tests/test_gen_edgecol.py::test_seed_fork_and_draw`.
  * Queued as `scratchpad/queue_zseed.sh` after map_anatomy.
* **Time** - 2 train-h forked from hold1 at constant LR 1e-4 (hold1's own), with evals every 30 min on the prior
  seed. Then about 40 card-min of reads.

## map_anatomy and the queue (2026-12-06)

* map_anatomy is written up in [part
  32](../docs/generation/palette-index/coarse-to-fine/8-any-vs-raster/32-what-the-carried-map-does.md).
  The map is an iterative solver, not a memory, so the seed cannot do its job. The seed's role is the tie-break the
  first few percent of commits make today, untrained and leaning to open boundaries.
* zmap (map off: hold1, zseed1 prior and post) is cut to seeds 100 and 200. The predicted gaps are several DINO, and
  it only tests the theory. The prediction is that the seed does not replace the map.
* The rule's control fork is automated (`scratchpad/queue_zctl.sh`, after eqtime). It runs only if the prior read
  beats 6.792 by 0.3 or more.
* If the seed carries layout (post well ahead of zero), [todo/213](213-deep-map-training-with-the-seed.md) retrains
  A on its deep map with the seed.

## Results (2026-12-07)

All on bmshare1 best, revise 0.3; DINO means over seeds 100-800 (post and zero: 100-400).

| read | DINO | pixel | link share (real 0.722) |
|---|---|---|---|
| hold1 | 6.792 | 0.738 | 0.724 |
| zseed1 prior | **6.242** | 0.759 | 0.763 |
| zseed1 post | 6.216 | 0.723 | 0.727 |
| zseed1 zero | 6.375 | 0.749 | 0.766 |
| zctl1 last (no seed, same 2 h) | 7.133 | 0.755 | 0.718 |

* **The seed is the gain, not the time.** Prior beats the control on all 8 seeds (by 0.89 on average) and hold1 by
  0.55. The control drifts worse than hold1 at 1e-4. zctl1's best.pt was its step-0 eval (hold1 itself), so the
  queue's read of it repeated 6.792; `last.pt` was read instead.
* **The seed carries little layout at draw time.** post is ahead of zero by 0.16 (4 seeds, about noise), and prior
  ties post. KL rose to 11 nats with all 32 dims in use, so A reads the seed in training. The likely reading: a
  target that agrees with the seed's layout lets A stop hedging between layouts, and that skill holds for any seed.
  Only post brings link share to real; prior and zero over-cut (0.76).
* **The seed does not replace the map** (zmap, seeds 100 and 200, map off): hold1 14.48, zseed1 prior 16.90, post
  16.30.
* **Next:** the cooldown the rule asks for (`scratchpad/queue_zcool1.sh`, after tinyfull: 24000-step linear decay
  from zseed1 best, then best and last on 8 seeds). todo/213's gate (post well ahead of zero) is not met.
* **zcool1, read 2026-12-07:** the cooldown lost. last.pt 6.508 against best.pt 6.242 (8 seeds, prior seed), worse
  on 7 of 8 seeds. best.pt was its step-0 eval (zseed1 best), so the read repeats zseed1's 6.24. In-run 1-seed
  evals: 6.334 (step 0), 6.498, 6.395, 6.877. Link share stayed at 0.76 throughout (real 0.722), so a lower LR does
  not move the over-cut. This is the limit of this schedule (95 train-min of linear decay), not of the seed arm.
  zseed1 best stays the seed's best checkpoint and is the base for todo/213 (deepz1).
