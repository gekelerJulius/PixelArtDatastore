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
* **Code ready** - partial: `START`/`DUMP_ROWS`/`LAYOUT_PROMPTS` give the synthetic draws; the judge and the
  synthetic-data loader are not written.
* **Time** - ~1.5 h of card for both gates; the winner is hours (RL, synthetic) or days (conversion).
