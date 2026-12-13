# 184. Student objects: elicit or teach? Best-of-16, then synthetic data, RL or a SANA conversion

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
  against Iris h18 and zero-shot. **h18's critics as the start, 1 h**: already right about PixelDiT's fakes (accuracy
  0.84 -> 0.91, so not gamed - a gamed critic's accuracy falls and the controller retrains it), flat fills mottled
  (not orphans: the drawn orphan share fell 0.104 -> 0.082): vs zero-shot siglip -0.043 [-0.080, -0.008], KID -0.020,
  R@1 +0.016 [-0.023, +0.062], but pixel +0.055 [+0.023, +0.087]. Fresh critics, as Iris's were, gave the same deltas at
  1 h (pixel +0.054
  [+0.027, +0.083]). Both inherit it from the warm start: 1,371 plain-flow steps alone are pixel +0.043 [+0.018,
  +0.069], siglip -0.043, KID -0.022 vs zero-shot, and the fresh run's DUO hour against that start is pixel +0.011
  [-0.003, +0.026] (a tenth of the gap to Iris), siglip +0.002 [-0.023, +0.027], R@1 **+0.055 [+0.016, +0.094]**.
  The critics cost nothing; the fresh run continues hourly (draws `pdduo2_{h}h`).
* **Fresh run, hours 2-4 (EMA draws, scene128)** - pixel 0.938 / 0.920 / 0.858, siglip 0.905 / 0.888 / 0.867, KID
  0.036 / 0.037 / 0.031, R@1 0.883 / 0.922 / 0.922. At 4 h it is pixel -0.033 [-0.090, +0.026], siglip -0.092,
  KID -0.033 vs zero-shot. It still trails Iris h18 (0.695 / 0.607 / 0.009) by pixel +0.191 and siglip +0.260, but
  the pixel gap fell by a third in an hour. Around 3 h the palette collapsed onto olive (27 distinct hues down to 8 on
  the qual sheet) and recovered by 4 h with no intervention. Quiet critics are not a stall: Iris's critics were
  near-silent while its bench was still rising. The bench uses fresh judges, so it does not depend on the training
  critics. From 4.2 h it runs every 3 h (`EVERY=3`), which gives the card back to training.
* **Throughput (2026-11-01, `probes/pixeldit_speed.py`, card alone)**
  - **Adopted: compile.** The rollout is ~70% of a step. `torch.compile(dynamic=True)` with two graphs (the bare
    block for no_grad calls, the checkpoint wrapper for grad calls), plus a real-arithmetic RoPE (inductor has no
    complex ops).
    - At 1024^2 the CFG pair goes 0.384 -> 0.261 s and a train fwd+bwd 0.871 -> 0.628 s.
    - Measured on the loop, a step is ~9.5 s including warm-up (~8 s steady), against 11.5 s eager.
    - The deploy draw goes 7.79 -> 5.69 s/image. Compiled vs eager on the bench: pixel +0.004 [-0.011, +0.018] and
      siglip -0.006 [-0.020, +0.008]. Each bound is under a third of the 3 h -> 4 h gain.
  - **Ruled out:**
    - Bigger batches: batch 4 is 7% per pair at 1024^2 and 0 at 512^2, because the card is already saturated.
      RAM does not help.
    - FP8: in the grad path it dies on token counts that are not /16. On the no_grad path it ties bf16 at batch 2,
      and gains 13% only at batch 4 (a recipe change), at 3x bf16's output error.
    - cuDNN attention: ties flash.
    - Fewer solver steps, measured on the deploy: 15 steps loses pixel +0.044 [+0.013, +0.076]; 20 steps loses
      pixel +0.029 [+0.010, +0.051]. So both stay at 25 steps.
    - That only shows the zero-adaptation cost. The model had trained through a 25-step rollout. So a fork was
      trained from the 4.0 h state, 4 -> 5 h with a 15-step rollout (`PD_STEPS=15`, `scratchpad/pixeldit_duo_st15`),
      and benched paired against the 25-step run's own 5 h.
      - The fork got 1.44x the updates (6.4 vs 9.25 s/step).
      - It still lost on siglip +0.026 [+0.001, +0.053] and prompt cos -0.006 [-0.010, -0.003].
      - Pixel +0.014 [-0.019, +0.046] is no tie: its upper bound is 3/4 of the 3 h -> 4 h gain.
      - Fewer steps is a quality trade-off. Train to the peak at 25; cut steps (distil) only at the end, if at all.
* **Hour 5 (25 steps, compiled)** - pixel 0.891, siglip 0.894, KID 0.037, R@1 0.883. That gives back some of
  4 h's pixel gain (vs zero-shot pixel +0.018 [-0.034, +0.069]) and keeps siglip -0.065 and KID -0.027. The critics
  still update. If 8 h does not beat 4 h, look at it then.
* **Hour 8: colour collapse** - pixel 0.970, siglip 0.970, KID 0.120 (4 h: 0.031). 93 of 128 draws share one
  green hue that 4 reals in 128 have, and mean saturation is 156 against the reals' 116. Cause: no critic reads global
  colour at this scale. SigLIP is weak on hue, and the pixel critic sees 64 px crops, about 2% of a 512 px scene,
  where a flat green field looks fine. A 5-fold logistic probe on a sqrt 8^3 RGB histogram (`probes/col_auc.py`)
  tells reals from draws at AUC: zero-shot 0.911, 4 h 0.885, 5 h 0.913, 8 h 0.974, Iris h18 0.734. The tell was there
  and no critic was reading it.
  - **Colour critic** (`W_COL`, an MLP on the same histogram, soft-binned so it is differentiable), 4 -> 5 h: pixel
    0.879, siglip 0.886, KID 0.034, AUC 0.887, against the control's 0.891 / 0.894 / 0.037 / 0.913. Stopped at 5 h
    (`scratchpad/pixeldit_duo_col`, resumable) for Iris parity, below.
  - **Iris parity (owner, 2026-11-02)**: do what h18 did except where the model forces a difference.
    - Projection: Iris projects every solver x0 onto the grid, and from T_FIT 0.2 onto a palette fitted to that x0
      (Lloyd refits until 0.1), straight-through in the rollout. PixelDiT drew free and was snapped once at the end.
      `PD_PROJ=1` ports it as DPM-Solver's `correcting_x0_fn` (`pixeldit_draw.Project`) for both the draw and the
      rollout. Kill-gate: s4h drawn with it, paired against its snap-after draw.
    - Whole-image critic (`W_FULL`): a ResNet18 on the full native at 2x NEAREST, beside the 64 px crop critic. Iris's
      4 crops covered a 64-192 px native; on a 512 px scene they cover 2%, and nothing judged composition.
    - Projection kill-gate, zero adaptation (s4h, `pdproj_4h_fin` vs `pdduo2_4hc_fin`): pixel +0.021 [+0.001, +0.042],
      siglip +0.031 [+0.013, +0.051], R@1 -0.002, 5.76 s/image. A third of the 3 -> 4 h gain, the same untrained
      cost as 15 steps showed, so not a kill: it is trained through (`scratchpad/pd_iris.sh`, from 4 h).
  - **Tell census (`probes/tell_census.py`, scene128, 5-fold linear / MLP AUC)**. At 4 h: colour 0.870, Oklab L
    histogram plus L steps 0.846, reject.STATS 0.822, SigLIP pooled 0.920, SigLIP+stats 0.928. Iris h18: 0.734 / 0.634
    / 0.660 / 0.780 / 0.806. Together: colour+L 0.901, and adding STATS gives 0.903 (Iris 0.778 -> 0.785).
    - So L goes into the colour critic (`lum_hist`, 560-d). A stats critic would be redundant, and so would
      SigLIP+stats:
      +0.008 over SigLIP, which the token critic already reads.
    - The MLP never beats the linear probe at n=128, so this sample cannot ask for bigger heads. In training every
      critic
      sits well above chance (acc 0.75-0.87), so the critics already detect the tells, and the open question is whether
      the generator closes them.
  - Scale fixes found by the same review:
    - Reals are snapped at 128 colours, not 64: 48 of 128 prompts are "rich palette", with reals' median 213 colours
      and fakes drawn at 128.
    - The generator's crop pull reads 4-16 crops, covering a quarter of the image, instead of 4.
    - `Up4` never froze BatchNorm: its `train()` override only runs when something calls `.train()`, and nothing did.
      So Iris h18's crop critic trained on batch statistics. The one-image whole-scene critic sat at acc exactly 0.5
      (each image normalised by itself) and then died on a 1x1 layer4 map. It is now frozen at construction, which is
      a deliberate difference from h18.
  - **Taste readout** (`bench.taste`: pad.pref's weighted ridge, fitted once on 8,595 cards and frozen in the bench
    dir). It is a monitor, not a loss: it watches for draws scoring above their reals. Mean pref, with draw-minus-real
    against the reals' 3.85:
    - zero-shot 3.83 [-0.14, +0.09], Iris h18 3.80 [-0.15, +0.05].
    - DUO 1 h 3.38, 2 h 3.36, 3 h 3.32, 4 h 3.42, 5 h 3.26 [-0.69, -0.48], col 5 h 3.32, 8 h 2.66 [-1.29, -1.08].
    - DUO lost 0.45 of taste in its first hour and never recovered it, while pixel and siglip improved from 1 h to 4 h.
      That is a parity gap the critics are not closing, below the dataset and not above it.
    - The readout is right. On the 8 prompts that lost the most from zero-shot to 1 h (score -1.4 to -2.2), the 1 h
      draws flatten landscapes into horizontal colour bands, drop detail and empty the composition. The zero-shot draws
      are often richer than their reals. So DUO's first hour traded detail for pixel-art-ness, and the critics never
      bought the detail back.
    - **Taste hinge (`W_PREF` 0.3, owner 2026-11-02)**. The ridge is linear, so it folds into one direction on the
      unit SigLIP vector (`bench.taste_dir`). The training SigLIP's score tracks the stored one at r 0.90, MAE 0.11,
      and the offset cancels in a draw-vs-real hinge. It pushes up to the paired real's score and never past it, at
      0.3 of the MSE gradient (the title hinge's size). It is on from the pd-iris run's 5 h checkpoint, so its 5 -> 8 h
      step carries both the Iris-parity critics and this term.
  - **PixelDiT DUO collapsed again between 5 h and 8 h** (pdiris_8h: pixel 0.988, siglip 1.000, KID 0.301, R@1 0.578,
    pref -1.44; every draw is a flat light blue field). That is two runs out of two lost in the same window, so PixelDiT
    is closed for now and Iris resumes DUO from h18, which was stopped while still improving (owner, 2026-11-02).
    - pd-iris's EMA eval MSE at sigma 0.3 rose 0.0061 -> 0.0084 -> 0.019 from the step the taste hinge came on. The
      hinge reads frozen SigLIP, which an adversarial gradient can satisfy without real detail.
    - pdduo2 had no taste term and flat eval MSE, and collapsed anyway. So some drift goes unseen by the eval, and
      only a draw shows it.
    - On a quarter of the G steps the adaptive weights went uncapped to ~1e9 (lam_near: the term's last-layer
      gradient is ~0). Under the global clip, that term then was the whole update. It is now capped at 1e4, like
      Iris's.
    - Cost does not rescue it: PixelDiT is 11.2 s/step against Iris's 8.8, and 5.70 s per 1 MP draw.
* **Code ready** - partial: `START`/`DUMP_ROWS`/`LAYOUT_PROMPTS` give the synthetic draws; the judge and the
  synthetic-data loader are not written.
* **Time** - ~1.5 h of card for both gates; the winner is hours (RL, synthetic) or days (conversion).
