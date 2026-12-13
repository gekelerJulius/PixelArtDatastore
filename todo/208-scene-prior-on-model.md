# 208. The scene prior draws on-model: autoregressive, then two stages

* **Status quo** - The AR prior arp3 (palette before plan, 120 train-min, all cells at T 0.8, palette T 1) was the
  deploy prior. In the chain (A hold1, B coolb1) on six paired seeds it reads DINO 6.83 against cap's 7.15 (-0.32, CI
  -0.71 to +0.08), stat_gap 0.21 against 0.25, CLIP and struct ties. Palette first fixed arp1's lost colours (stat_gap
  0.36). Two stages lost (pbchain2 7.70 / 7.04), and retrieval reads 1 DINO worse than cap.
  [Part 25](../docs/generation/palette-index/coarse-to-fine/8-any-vs-raster/25-an-autoregressive-prior.md).
  chain4 (2026-12-10, hold1 + bmshare1 T 0.3, revise 0.1, arp3c): the prior's inputs cost +1.63 ± 0.21 DINO over
  real ones (5.35 against 3.72; plan +1.58, palette +0.86) and +0.038 on the paired dino probe, as large as A's
  share. B reads shares no stage gives at deploy.
  [Part 34](../docs/generation/palette-index/coarse-to-fine/8-any-vs-raster/34-b-cooled-and-the-sampler-resweep.md).
  chain5/7/8: caption guidance on the prior's cells and palette, 1.5 -0.28 DINO (4 of 4 seeds, stat_gap to the real
  level), 2 +0.21 and caption top5 37% to 56%, 3 +2.66 for 57%. **The deploy prior draws at guidance 2 / 2**
  (owner, 2026-12-10; `probes/palette/deploy_chain.sh`): DINO 5.56, caption top5 56% against 64% on real inputs.
  [Part 35](../docs/generation/palette-index/coarse-to-fine/8-any-vs-raster/35-caption-guidance-on-the-prior.md).
* **Improvement** - A chain that gains from the prior's draws. Yardstick: the chain read (`probes/palette/e2e_read.py`)
  on six seeds paired by `probes/palette/chain_paired.py`, deploy arm at least 0.2 DINO FD under the current best, CLIP
  FD and stat_gap no worse. The plan c2st and held NLL are not yardsticks: they missed the chain three times (part 25).
* **Code ready** - yes: `probes/palette/prior_ar.py` (`ORDER=pal`, scratchpad/arp3), `AR=1` in e2e_read.
* **Time** - 2 card-hours a prior run plus a 30-min chain read; planb1 is 1 card-hour.

Ranked arms (owner 2026-11-23: AR first, two stages second, lookup only as an oracle yardstick):

1. **Guidance that keeps 3's identity at 2's cost.** Guidance 3 overshoots into busy plans (regions 138 to 247,
   lone pixels +0.019): the guided logits lift rare tokens. Min-p (0.05, 0.1) on the guided logits cuts that tail
   (rule 74's mechanism). Read 2026-12-10 (minp1, `scratchpad/minp1/cfg3_mp10.log`): 3 / 3 with min-p 0.1
   against chain7's 2 / 2 buys caption top5 0.558 -> 0.608 (+0.051 se 0.016) for DINO +1.19 +- 0.38 (worse on
   4 / 4 seeds), CLIP +0.50, the other judges flat. The sheet shows louder, flatter colour. Min-p does not keep
   3's identity at 2's cost: it is the same trade on a different dial. Closed; the one model's guidance is read
   on its own curve. 2 / 2 with min-p was cut with next1 (todo/219).
2. Dropped (2026-12-10): the one model's pointer head reads no shares (todo/219). **B's share source.** bmshare1 reads
   each colour's share of the window, and at deploy it gets an even spread
   over the drawn palette. Read its cost first: the real-input bench with the real palette and even shares (one
   eval, no training). If it is over 0.3 DINO, the prior draws a share per slot or B trains with shares dropped.
3. Superseded by todo/219. **Guidance trained in** (owner's question, 2026-12-10): a student prior fitted to the guided
   logits at 2 / 2, so a draw costs one pass instead of two. It buys speed, not quality: the student reaches the teacher
   at best. Only when draw time binds.
4. Superseded by todo/219. **A bigger AR prior or more data**, only with a reason: 240 train-min tied 120 in the chain
   (arp2, part 25), so
   capacity or data, not time, would have to be what limits it. The chain trains on 146k of 1.95M lossless scenes
   ([todo/199](199-scene-data-13x.md)); after guidance it still costs 1.8 DINO and 9 points of caption top5.
5. Done: palette first (arp3, the deploy prior: stat_gap 0.21, DINO -0.32 against cap), longer training (arp2, a tie),
   two stages (planb1) and retrieval (an oracle, worse than cap), an LR cooldown (arp3c, +0.13 DINO, a tie), caption
   guidance (chain5/7/8, deployed at 2 / 2), cells cooled to T 0.7 (+0.38, lost).

Ideas for later are in [209](209-a-and-prior-together.md): whether A and the prior should share what they know.
