## 184. Student objects: elicit or teach? Best-of-16, then synthetic data, RL or a SANA conversion

* **Status quo** - The student's coarse layout ties Iris's (layout KID 0.0098 vs 0.0058, `probes/layout_metrics.py`),
  but its objects melt: started from its own t 0.6 state, sduo4 h2 benches R@1 0.508 / KID 0.144, against 0.914 /
  0.061 from SANA ft8615's (paired R@1 -0.406 [-0.500, -0.320], student-duo.md). Iris KD at high t, DMD from Iris,
  DDO, DG, the 4B encoder, double depth, autoguidance and the DUO_TXT hinge are all closed (time-budget.md,
  student-recipe-review.md).
* **Improvement** - two gates choose the lever. (1) Best-of-16 on scene128 picked by a qwen3-vl yes/no judge: if
  the picks reach R@1 ~0.8 the objects are in the student's distribution and RL elicits them (DiffusionNFT,
  2509.16117, with the VLM reward and the critics kept as realism terms). (2) Synthetic-data gate: the 3,000 cached
  ft8615 layouts finished by sduo4 h2 (~25 min), mixed 1:1 with reals at t >= 0.6 for 1 h from w3, against hi_re
  (2608.16887 Takeaway 3). Yardstick for either: the student alone on scene128, R@1 and cos up with KID held, paired
  against its control. If both fail, the 97M body cannot hold the objects: convert SANA-0.6B to pixel space
  (2610.09450 § 4: ridge-fitted input projection, trunk LR scaled, 1:1 self-generated + real, pixel head).
  A text-matching DUO critic (mismatched real captions as fakes) is the cheap add-on, judged by the VLM, not SigLIP.
* **G1 measured (2026-11-01, `probes/best_of_n.py`, sduo4 h2 from noise, 8 steps + finish, 16 seeds)** - R@1
  single draw 0.396, any-of-16 0.898, qwen3-vl 0-10 pick 0.508 (paired vs seed 0: +0.133 [+0.055, +0.211], pixel /
  siglip / KID unmoved within +-0.04), SigLIP-cos pick 0.836 (circular: it picks on the yardstick). So the objects
  *are* in the distribution, but the VLM judge ranks them weakly (Spearman 0.40 with cos), so a VLM reward is the
  weak link for RL, not the student. The pick still loses to Iris h18 on siglip (+0.368), KID (+0.104) and R@1
  (-0.391 [-0.484, -0.289]) and ties it on pixel (+0.007 [-0.074, +0.091]). PixelDiT-1.3B (pixel space, web
  scale) is the parallel lever: its full fine-tune fits the card at 7.3 GiB / 0.31 s per step at 512
  (`probes/pixeldit_fullft_mem.py`). Zero-shot at its 1024^2 training area + the deploy finish it ties Iris h18 on
  scene128 R@1 (-0.008 [-0.078, +0.062]) at KID 0.064 and loses on pixel (+0.224) and siglip (+0.352); at long side
  <= 512 it collapses (R@1 0.24), and per k the area, not patch alignment, decides it. Gate 2 is a 1 h all-weights
  fine-tune (`probes/pixeldit_ft.py`: area-sized integer-NEAREST canvases, 25% at 512^2) - not an adapter, which
  saves little of a step whose cost is the backward through the base (owner, 2026-11-01).
* **Gate 2 is h18's DUO, not plain flow (owner, 2026-11-01)** - plain flow took Iris no further than tmu1; the
  critics took it to h18. `probes/pixeldit_duo.py` runs iris_caption's DUO on all 1.3B weights, warm from 1,371 flow
  steps: the deploy draw (DPM-Solver++ 25 steps, CFG 4.5) with gradient through 2 random cond-row calls, h18's SigLIP
  and ResNet critics, the matching critic (text branch restarted for Gemma's 2304-d states), title hinge, orphan and
  near excesses, flow MSE under them. Adaptive weights read the final layer (a per-term copy of all gradients is 2.6
  GB); host fp32 EMA. To fit 12 GB the adversarial backward runs before the MSE and a G step's MSE is row j alone:
  10.9 s/step, peak 9.75 GiB, ~165 G steps an hour; `scratchpad/pdduo.sh` benches every hour
  against Iris h18 and zero-shot.
* **Code ready** - partial: `START`/`DUMP_ROWS`/`LAYOUT_PROMPTS` give the synthetic draws; the judge and the
  synthetic-data loader are not written.
* **Time** - ~1.5 h of card for both gates; the winner is hours (RL, synthetic) or days (conversion).
