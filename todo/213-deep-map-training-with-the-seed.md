# 213. Train A on its deep map, with the seed carrying the layout choice

* **Status quo** - A trains on one pass over its own first guess, but draws with a map iterated hundreds of times.
  That iteration is worth about 12 DINO, and it leans to open boundaries (138 regions against 149 real), unshaped by
  training ([part 32](../docs/generation/palette-index/coarse-to-fine/8-any-vs-raster/32-what-the-carried-map-does.md)).
  Two earlier tries lost, chain1 (DINO 7.11 to 8.34) and deep1 (10.25 against 6.81). But both carry confounds that
  leave the idea open (part 32's table):
  * real commits, so the map in training is nearly always right and A learns to trust it;
  * a real target that can disagree with the layout the map chose;
  * no gradient through the passes;
  * a stop signal scored on the first-guess map;
  * 60 min (deep1), and 32-fold window reuse (chain1).
* **Improvement** - a fork of zseed1 (todo/212), so the encoder's seed tells the map in training which layout the
  real window took, and the real target agrees with the map that follows it.
  * A share of the steps (start at a half) builds the map over K gradient-free passes on real commits, as
    `probes/palette/deep_map.py` did. The last 2 passes carry gradient. The rest are plain steps, so A keeps its
    first-guess skill.
  * The stop signal is the held BCE under the deep map, beside the plain held BCE. Then 3 train-h at 1e-4, with draw
    reads every hour, judged on 8 seeds at the end against zseed1 best on the same B.
  * **Rules:**
    * beats zseed1 by 0.3 DINO or more: a cooldown and a deploy read;
    * loses, with link share above real's: A still over-trusts the map, so the next arm draws a share of the training
      commits from A itself (with rule 26's warning about real targets on own context);
    * ties: the iteration's bias is not what training can move, and the arm closes with that reason written down.
  * **Gate:** zseed1's post read well ahead of zero, so the seed carries layout. Without that, run it on hold1 with
    the on-policy commits arm first.
* **Gate, read on 2026-12-07:** not met as written (post 6.22 ≈ zero 6.38). Run anyway (owner's go): the gate asked
  whether A uses the seed in training, and it does (KL about 11 nats, all 32 dims). That the draw-time seed does not
  matter does not hurt this arm, which needs only a training target that agrees with the seed.
* **Code ready** - yes (2026-12-07).
  * `nets.a_loss(deep_k, deep_grad)` and `train.deep_k` / `deep_grad` / `deep_share`. Passes run on nested shares
    (i / (n - 1))^2 of the known links, the draw's sq schedule. Test: `tests/test_gen_edgecol.py::test_deep_map_loss`.
  * `train.py --eval-seeds 0,900`: best.pt follows the mean of 2 draw seeds, since one seed's DINO is noisy and the
    held BCE parted from the draw in tinyfull. That replaces the "held BCE under the deep map" stop.
  * `--grad-ckpt` (`probes/palette/deep_map_mem.py`): at batch 4 a deep step takes +1085 MiB of activations, +314 with
    checkpointing.
  * Queued as `scratchpad/queue_deepz1.sh` after zcool1: a 2-min smoke, then the deploy read (zcool1's pick and hold1
    on bmshare1/last.pt with merge on), then deepz1 (3 train-h from zcool1's pick), then the arp3 chain read.
* **Time** - 3 card-h, about 2 card-h of reads.
* **Result (2026-12-08): a loss, and not by over-trust.** deepz1 ran 6 train-h (owner raised it from 3 to let it climb
  out of its first-hour hole). The 2-seed draw eval went 5.86 → 8.96 at 30 min and stayed 9.1-9.7 to 360 min, so
  best.pt stayed step 0. On 8 seeds (bmshare1/best.pt, prior seed): last 9.38 DINO against the start's 6.24; struct
  0.724 vs 0.708, pixel 0.792 vs 0.759. Held bce50 flat at 0.056 the whole run.
  * Link share 0.769 against the start's 0.763 (real 0.722): the excess came with the seed line, not the deep map, so
    the "loses with link share above real's" rule's premise does not hold.
  * map_anatomy (`scratchpad/map_anatomy/{deepz1,zcool1}`, the fresh pass now given the draw's seed): the deep map
    trained the carried map's excess sharpness away (forced "over" at step 64: +0.028 against the start's +0.090) and
    with it the early commitment (free entropy at 64: 0.555 vs 0.505; branch agreement at t 64 / 128: 0.741 / 0.812 vs
    0.759 / 0.836). So the map's overconfidence is what the draw needs (part 32), and training it toward calibration
    costs about 3 DINO. Regions in the free draw rose (104.7 vs 95.9, real 149.3), so DINO does not read that shortfall.
  * Closed with that reason. Unresolved: longer training (flat for 5 h at 1e-4, under this schedule only).
    The next arm is on-policy, with a reward that does not punish commitment (todo/214).
