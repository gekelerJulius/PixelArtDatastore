# 218. A keeps the subject: identity, the chain's largest loss

Measured in
[part 35](../docs/generation/palette-index/coarse-to-fine/8-any-vs-raster/35-caption-guidance-on-the-prior.md),
rule 78.

* **Status quo** - Read by caption retrieval (`probes/palette/subject_match.py --text`, top5 among the bench's 256
  captions, chance 2%):
  * the reals 94.5%; B on the real links 90.6%;
  * A + B on the real plan and palette 64.4%: **A loses 26 points**;
  * the deploy chain (prior guidance 2) 55.8%: the prior another 9.
  A reads no caption. Its only content input is the plan, one DINO k-means code per 4 px cell, and the plan cannot
  say "Kirby": the codes are fitted for what is where, not which thing. DINO on real inputs (3.72) already sits at
  the real-vs-real floor (3.6-4.0), and the paired probes do not see identity (rule 78), so identity is this line's
  judge now.
* **Improvement** - Caption top5 on the real-input bench (`pad.gen.edgecol.eval` hold1 + bmshare1 at deploy
  settings, seeds 100-400, against `scratchpad/b216/brev01_b03`), paired per window, at least +5 points, with DINO no
  more than 0.2 worse and struct and stat_gap no worse. Then the same on the deploy chain
  (`probes/palette/deploy_chain.sh`). Real-window retrieval (`subject_match.py` without `--text`) is the guard
  against a draw that games the caption read.
* **Code ready** - arm 1 (`a.pcfg`, `a.pcfg_end` in `pad/gen/edgecol/draw.py`) and arm 2
  (`probes/palette/caption_pick.py`) run. Arms 3 and 4 are dropped (2026-12-10): the one model reads the caption
  itself ([todo/219](219-one-model-end-to-end.md)), so no more stage training.
* **Time** - arm 1's last reads and arm 2 run in next3 (about an hour).

Ranked arms:

1. **Plan guidance on A** (idea-survey I10): `lu + w (lo - lu)`, lu A's logits with the plan dropped to pk + 1, as
   A trained with plan_drop 0.1. Weights 2 and 1.5, and 2 for the first 30% of the steps only. No training.
   apcfg1 at 2 (real inputs, 4 seeds, paired): DINO 3.72 to 3.38 (3 of 4), CLIP FD -0.27, dino probe -0.064 and
   real-window top5 +5.9 points (4 of 4), caption top5 +3.1 ± 1.3; stroke +0.056, pixel +0.079, struct +0.024
   worse on 4 of 4. The sheets read better overall, and the owner takes the trade (2026-12-10). At 1.5: DINO 3.22
   (-0.50, 4 of 4), stroke +0.013 and pixel +0.049 (a third and two thirds of 2's cost), caption top5 +2.9,
   real-window top5 +4.0: 1.5 beats 2. 2 for the first 30% of steps only: DINO -0.18 ± 0.14 (3 of 4), pixel
   +0.101 and stroke +0.052 (worse than 2 on all steps), caption top5 +4.9 ± 1.4: guidance only early buys identity
   but not realism, and costs more texture. Guide every step. 1.5 on the deploy chain's own plan (adeploy1,
   2026-12-10, against chain7's cfg2, 4 seeds paired): DINO 5.56 to 4.53 (-1.04 ± 0.24, 4 of 4), CLIP FD -0.36
   (4 of 4), dino probe -0.027, caption top5 0.558 to 0.594 (+0.036 se 0.014); pixel +0.057 (3 of 4 worse),
   stroke +0.014, struct -0.010. The sheet is cleaner at the same layout. The deploy chain's new best: deploy_chain
   with `--apcfg 1.5`. The finer weight sweeps (next1/next2) were cut when the one
   model started (todo/219): they tune a stage that is being replaced.
2. **Is identity in A's spread? Pick by caption.** pick9 cached 8 draws a window on real inputs. Keep each
   window's draw whose SigLIP2 image sits nearest its own caption, and judge the pick by real-window retrieval and
   DINO, not by the caption read it was picked on. capick1 (2026-12-10, 256 windows, one draw seed): caption top5
   64.5% to 78.1% (+13.7 ± 2.5) and real-window top5 78.5% to 87.1% (+8.6 ± 2.7), both in the SigLIP space it was
   picked in; DINO-space top5 79.7% to 81.6% and top1 64.1% to 62.5%, the read it never saw; DINO FD 3.52 to 3.46,
   stroke +0.058, pixel -0.048. Most of the gain is the picker's own space (rule 62): the spread holds some subject,
   less than the SigLIP reads say. Large: the subject is there to select, a best-of-k deploy
   option and a reward for arm 4. Small: A cannot draw the subject from its inputs, and arm 3 is the route.
3. Dropped for todo/219. **A reads the caption.** The SigLIP2 caption vector as a global token through a zero-start
   layer, fine-tuned from hold1 with the caption dropped 10% of the time, so caption guidance on A comes free. The plan
   says where, the caption says what. Against: part 03 dropped the caption vector for L4, since it existed for 6% of
   rows and described the whole scene, not the crop. The prior now reads data v2's full caption (`F.full`) on every
   window and guidance on it paid; check first that A's training windows carry it too.
4. Dropped for todo/219. **GRPO on A with an identity reward**: the caption similarity of the finished draw, guarded by
   DINO and the pixel critic per eval.guarded (rule 72). grpo1-3 rewarded realism and traded layout for texture
   (todo/214). A reward for the subject asks for something the texture cannot give. The owner's caution holds: picks
   never wrote in by self-distillation, so read it against arm 2's pick, the most it can reach.

Also open: the plan's code book was fitted for semantics at 4 px; a finer or identity-aware plan
([todo/215](215-a-coarse-code-that-commits.md)) is the slow route, if arm 3 shows the caption is not enough.
