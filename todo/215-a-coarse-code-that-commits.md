# 215. A coarse code that commits: learned discrete layout codes for A, and a detail level

Owner's idea (2026-12-08), worked through in
[part 33](../docs/generation/palette-index/coarse-to-fine/8-any-vs-raster/33-on-policy-reads-and-the-coarse-code.md).
The owner may not get to it soon. It is written down so the reasoning is not lost.

* **Status quo** - The chain is already coarse to fine: arp3 draws a plan of DINO k-means codes per 4 px cell, A
  draws links, and B colours. The coarse information is the wrong kind:
  * A given the window's own real plan reads 6.79 DINO (floor 3.6-4.0);
  * a real plan from another window loses about 1;
  * a whole-window seed encoded from the real window (zseed1 post) bought 0.16 over zero;
  * the real detail level as a token (det1) tied.
  The codes are fitted for semantics (what is where), not for the decisions that make the pixels agree (which
  boundaries close).
* **Improvement** - Codes fitted for sufficiency.
  * **The model.** An encoder maps the real window to a coarse grid of discrete codes (FSQ or VQ, 8-16 px cells, a
    few bits a cell). It trains jointly with a fork of hold1, which reads the codes as a second plan and rebuilds the
    links from them.
  * **Why it might work.**
    * Hedging comes from the loss, not the representation. A stage that samples discrete codes commits, and a
      bottleneck keeps in the codes what A cannot infer.
    * Windows with similar layouts share codes, which is the owner's pair idea learned rather than mined. Pairs from
      the DINO clusters could add a contrastive term later.
  * **Detail level.** One per-window scalar (log regions, or mean region area), drawn first and read by every stage,
    so the codes do not carry it and larger scenes keep one style. Pixel art is drawn at many levels of detail, and
    the native pixel size normalises only the grid. det1's lone-pixel token tied, so try a region-based scalar, or
    only inside the code.
  * **Yardstick, an oracle first.** A on codes encoded from the real window, 8 seeds, against hold1 on the real plan
    (6.79).
  * **Rules.**
    * Ahead by 0.5 DINO or more, with no guard broken (eval.guarded): the code carries what A lacks. Then a prior
      over the codes (arp3's recipe) and the chain read.
    * Inside 0.3: A ignores the code at draw time, zseed1's warning. Try fewer bits or a larger cell once; if it still
      ties, close it with that reason written down.
    * If it ties and the ladder's bce90 is flat over the channels kept (owner, 2026-12-08): weight training further
      toward the start of a draw, where A must lean on the code. The hide rate is already U^(1/3) (`rp = 3`: mean
      0.75, 27% of batches above 0.9), so try `rp = 6` (median 0.89) or a floor near 0.7, on cq2's setup. rp was
      raised 1 → 2 → 3 and never past it, so hold1 alone is tested first (`scratchpad/queue_rp.sh`, after cq3): rp 6
      and 12 on zctl1's setup (2 h from hold1 at 1e-4, rp 3, last.pt 7.133). **rp6 last.pt 6.730** (2026-12-09,
      8 seeds, regions 141.8): paired, 0.403 (se 0.121, 7 of 8 seeds) below zctl1 last, a tie with hold1 (-0.063, se
      0.111). At rp 3 more training drifts worse; at rp 6 it holds. **rp12 last.pt 7.178**: 0.448 (se 0.156, 7 of
      8 seeds) above rp6; its 1-seed evals rose 6.384 → 6.849 → 7.210 over 30/60/120 min. rp 12 is too high.
      Ladder (held BCE by hide rate 0.02 / 0.5 / 1.0): hold1 0.0180 / 0.0572 / 0.5132, rp6 0.0189 / 0.0571 / 0.5086,
      rp12 0.0197 / 0.0586 / 0.5035. Nearly filled windows lose 5% (rp6) and 9% (rp12), fully hidden ones gain 1-2%:
      a small trade-off, not yet worth a model split. Next: rp6c (`scratchpad/queue_rp6c.sh`), rp6 forked 1 h at
      rp 6 with an LR cooldown 1e-4 → 0, then rp12 best.pt on 8 seeds.
    * **Reflection (2026-12-09, CPU).** `probes/palette/read_table.py` (8-seed reads side by side) and
      `a_calib_ladder.py` (bias, over-confidence, ECE and gradient noise by hide rate). No teacher-forced number
      orders the models: zctl1 has the best low-hide BCE and calibration of the forks yet reads 7.133, rp12 the best
      BCE at full hide and 7.178. All are calibrated to ±0.001 below full hide and over-join at full hide (+0.016 to
      +0.026). hold1's batch gradients agree at full hide (cosine 0.84) and are noise at 10-50% (0.01-0.03): the
      high-hide signal is strong, not weak. What does order them is the draw's link share (0.718 for zctl1, rp12, cq3
      against 0.724 for hold1, rp6, cq1) and the lineage: every fork after cool1's cooldown drifts at constant LR
      (hold1 last +0.21 on 4 seeds, zctl1 +0.34). cq1 (a dead code, zctl1's recipe) reads 0.19 (se 0.09) below zctl1,
      so a run-to-run gap near 0.2 is noise, and cq3's -0.18 against zctl1 does not show the code helps.
    * Before either rule counts, sweep the bits per cell: a code that rebuilds the window exactly only moves the
      problem into the prior. Report the code's entropy next to the gain.
* **Code ready** - yes (2026-12-08): `Arch.cq / cqs / cql`, `LinkNet.code` (FSQ, straight-through, nested channels:
  train.py keeps the first k of cq, k uniform over 0..cq, so one net reads every bit budget and k = 0 is hold1's task),
  `ADraw.z` post / zero / shuf with `ADraw.cqk`, and `probes/palette/code_ladder.py` (held BCE by channels kept, a
  shuffled code, level entropy). Test: `test_coarse_code_fork_and_draw`. Queued as cq1 (`scratchpad/queue_cq.sh`):
  6 channels x 5 levels on 8 px cells (up to 14 bits a cell, 890 a window), 2 h from hold1.
* **cq1 was a dead code, not an answer (2026-12-08).** Level entropy 0 on every channel, one code a cell over the
  bench, bce90 flat 0.2966 for k = 0..6 and shuf. The fresh encoder's outputs sat at 0.02 ± 0.005, every cell rounded
  to level 0, and with `cqin` at zero neither got a gradient. The test had set `cqin` random before its gradient check.
  Fixed by a per-channel GroupNorm at the encoder's end (all 5 levels used at step 0), and the test now checks the zero
  start. cq1's other reads were dropped; its post read stands as a replicate of zctl1 (2 h from hold1 at rp 3).
* **Owner's choices (2026-12-08).**
  * 16 px cells first. Whatever A gets from the real window, a prior must draw at deploy, and 8 px codes push that
    prior toward detail.
  * The code replaces the DINO plan (`arch.cqrep`: A reads the dropped plan), against keeping it beside. DINO
    features are not only semantic: a masked-reconstruction objective also puts structure and shape in them.
  * No pair or contrastive term. The detail scalar is read before it is built: code_ladder's `detail_r2` (held R^2
    of log real regions from the code's per-window level mean and std). Near 1 means the code already carries it.
  * Queued (`scratchpad/queue_cq2.sh`, after cq1): cq2 (16 px, 8 x 5, replaces the plan) and cq3 (the same beside
    the plan), iFSQ bound, 2 h each from hold1, ladder, 8-seed post read.
  * A side read from the smoke run: hold1 with the plan dropped loses almost nothing in held BCE (0.0568 against
    0.0566 at 50%), so the plan's DINO worth is in the draw, not one pass.
* **cq2: the code cannot replace the plan (2026-12-09).** Alive this time (level entropy 2.0-2.25 of 2.32, 222
  codes a cell over 256 windows) and used: bce90 0.3183 → 0.3117 for k = 0..8, shuf 0.3367; bce50 flat. detail_r2
  -0.08. best.pt is the 60-min eval (the 120-min one broke pixel_auc and link_share). DINO on seeds 100, 200: zero
  16.25, shuf 14.99, k2 14.05, k4 13.63, post 13.07; post on 8 seeds 12.92 against hold1 6.79. Each channel pays, and
  regions and link share sit near real, but the code carries far less layout than the DINO plan. Replacing is closed.
* **Owner (2026-12-08): pressure without a plan copy.** Plan dropout (plan_drop 0.5) was rejected: it trains the code
  to stand in for the plan, the cq2 failure, not to carry what the plan lacks. The pressure is the hide rate instead:
  cq4 = cq3 at rp 6 (`scratchpad/queue_cq4r.sh`, after the rp ladder), read against rp6 (no code, same rp).
* **cq3 (code beside the plan) at 30 and 60 min: 5.845 and 6.319** on 1 seed against zctl1 6.853 / 7.493 and cq1
  6.565 / 6.618, but **the 8-seed read of best.pt (30 min) is 6.951**: hold1 6.792 (cq3 worse on 6 of 8 seeds),
  cq1 6.943 (tie), zctl1 last 7.133. The 1-seed eval was a lucky seed (cq3's seeds span 6.55-7.43), and so was the
  sheet read (one solid region for the mug and globe): compare sheets over seeds before reading them. Ladder: bce90
  0.2987 → 0.2970 for k = 0..8, shuf 0.3011: alive, trusted, barely needed beside the plan. The ceiling fails, so
  the prior's gate (`scratchpad/queue_cprior.sh`, post < 6.9) stopped it. Built and tested for a later code:
  `probes/palette/code_cache.py`, `probes/palette/code_prior.py` (arp3 continued by the code) and `a.z=file`.
  Seeds 100, 200: post 7.24, zero 7.30, shuf 8.09, k2 7.06, k4 6.71; k4 on 8 seeds 6.985. A follows the code (a wrong
  one costs 0.85) but the right one adds nothing over the plan: at rp 3 the code is redundant with it. A 2-seed mean
  moved 0.5 (k4), so only 8 seeds decide.
* **Owner (2026-12-09): the code prior sees everything the chain has drawn, not the plan alone.** A prior on the plan
  only can add no information, only commitment. Condition it on caption, palette slots, geo and the plan (all drawn
  by arp3 before A), never on the real window. Read: the share of the post - zero gap that prior codes recover, plus
  one ablation a condition to see which carries it (the caption read 0.3% of G7's NLL).
* **Literature (2026-12-08)** - nothing covers a code beside a decoder that already sees partial real context.
  * iFSQ (arXiv 2601.17124): tanh bunches levels at the ends; `2 sigmoid(1.6 y) - 1` evens them (`arch.cqsig`). Its
    AR prior did best at about 4 bits a token and worse above, so the ladder's small-k end is where a prior is easy.
  * ChannelTok (2606.04461): nested channels by prefix dropout, as here (k uniform, half the batches full); early
    channels carry global structure. FSQ ties or beats BSQ at every budget, so FSQ stays.
  * MacTok (2603.29634): a decoder ignores the latent unless its input is hidden. Here that is the hide rate: the
    code can only pay at high rates (bce90), so a fork biased to high rates is the lever if A ignores it.
  * Latent denoising (2507.15856): latents that survive corruption are easier for a generator. If the oracle passes,
    per-cell code dropout in training gets a prior-friendly code and lets A read a partial code.
  * RecaP (2611.33261): at fixed reconstruction, code choice can favour predictability under the prior: a later
    lever for the prior stage.
  * Generative representation learning (2610.20533): reports DINO and LeJEPA suppress features a generator needs.
    That supports a learned code over DINO's, but not that the plan is only semantic.
* **Framing (2026-12-08, part 33).** A spatial discrete latent for A (VQ-VAE with a prior): masked diffusion
  conditioned on sampled codes. No KL term, so the risk is not collapse but redundancy: the code helps only where
  context is missing, and in a draw A may follow its own links. One level until the oracle answers; more levels
  (VAR-style) come with larger scenes.
* **Time** - about 1 day of code; 3 card-h of training and 1 card-h of reads for the oracle. The prior only if the
  oracle passes.
