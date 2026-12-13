# Iris KD as a high-t expert (2026-10-26): Iris adds a little, and the expert costs as much

previous: [The gate before Iris KD (2026-10-26): passed, and by a wide
margin](06-the-gate-before-iris-kd-2026-10-26-passed-and-by-a.md) · part of [What a 10-minute budget per image changes,
and what it does not (2026-10-26)](../time-budget.md) · next: [DDO round 1 trained, bench deferred; where the separation
lives (2026-10-26)](08-ddo-round-1-trained-bench-deferred-where-the-separ.md)

`scratchpad/gate_kd.sh` cached 3,072 guided DDO-Iris x0 targets at t in [0.6, 0.98] (CFG 4.5, STYLE_CFG 9; 0.48
img/s, 1.8 h). It then fine-tuned two high-t experts from w3 for 1 h each (`T_FLOOR=0.6`, LR 1e-4 rewarmed over
300 s, 900 s sqrt cooldown). hi_kd took the KD target on 30% of batches; hi_re trained on reals only. Each was drawn
above t 0.6, with w3 below.

| arm | pixel | KID | recall | precision | R@1 |
|---|---|---|---|---|---|
| w3_r | 0.631 | 0.172 | 0.173 | | 0.484 |
| hi_re (control) | 0.750 | 0.183 | 0.175 | 0.602 | 0.586 |
| hi_kd | 0.676 | 0.169 | 0.171 | 0.648 | 0.531 |

Paired differences:

| pair | pixel_ens | KID | R@1 |
|---|---|---|---|
| hi_kd − hi_re | -0.030 [-0.073, +0.010] | **-0.014 [-0.030, -0.002]** | -0.055 [-0.156, +0.047] |
| hi_kd − w3_r | +0.049 [+0.005, +0.091] | -0.003 [-0.017, +0.011] | +0.047 [-0.055, +0.141] |
| hi_re − w3_r | +0.079 [+0.046, +0.114] | +0.011 [-0.004, +0.026] | +0.102 [+0.000, +0.195] |

* **Iris's targets beat the control on KID**, but by -0.014. The hybrid gate's headroom was 0.123 (0.172 → 0.049),
  so this recovers about 11% of it.
* **The specialisation costs about as much as Iris adds.** The control is worse than w3 on pixel (+0.079) and leans
  worse on KID. hi_kd is therefore at w3 on KID and worse on pixel. Re-warming a cooled release to 1e-4 and
  cooling it again for only 15 min probably accounts for most of this. dmd1's ADV_W=0 control showed the same
  shape at 3e-5.
* Held-out L@0.9 did not move in either arm (0.1023 → 0.1021). At high t, the student's x0 error is saturated, so
  more regression toward a teacher or toward reals has little left to take.
* Scaling the cache to 30-50k images would cost 17-29 h of card, for a slope measured as 11% of the headroom per
  3k images, at KD_P 0.3. That is not the best next hour. The cache stays (`scratchpad/iris_kd_ddo`) for a later
  combination.

**Next: DDO on the student** (`DDO=dir`, `probes/student.py`). It is the method that took Iris from KID 0.07 to
0.03. It needs no teacher and no outside critic: the net's likelihood ratio against frozen w3 is the discriminator.
It grades the student's own samples, the thing regression never sees. If it moves the high-t layout, it is the step
past the teacher that § D asks for. The noisy-x_t discriminator (DG) uses the same sample pool and is the fallback.
