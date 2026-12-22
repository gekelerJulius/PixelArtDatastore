# § A measured on w3 (2026-10-26)

previous: [The order on the student](04-the-order-on-the-student.md) · part of [What a 10-minute budget per image
changes, and what it does not (2026-10-26)](../time-budget.md) · next: [The gate before Iris KD (2026-10-26): passed,
and by a wide margin](06-the-gate-before-iris-kd-2026-10-26-passed-and-by-a.md)

All arms are scene128, paired against w3_r (50 steps, CFG 3, raw weights). The columns are the deltas. The pixel
critic is pixel_ens, and named is the AUC on the named pixel statistics. Lower is closer to the reals everywhere.

| arm | s/image | pixel_ens | KID | named |
|---|---|---|---|---|
| w3_r (reference) | 1.18 | 0.631 | 0.172 | 0.993 |
| CFG 4.5 | 1.18 | +0.093 [+0.061, +0.124] | -0.006 [-0.018, +0.008] | -0.000 |
| CFG 6 | 1.18 | +0.130 [+0.087, +0.172] | -0.009 [-0.023, +0.008] | -0.007 |
| 100 steps | 2.36 | +0.034 [+0.003, +0.065] | -0.002 [-0.010, +0.005] | -0.001 |
| palette finish (student_pal) | +0.0 | -0.101 [-0.196, -0.007] | +0.012 [-0.001, +0.025] | **-0.198 [-0.257, -0.142]** |

* **The draw is measured at 1.18 s per image** at 50 steps on bench sizes up to 512. The estimate was 5-6 s. The
  1-minute target is 50x that.
* **Higher CFG and more steps buy nothing on KID and cost on the pixel critic.** CFG 6's KID gain is bounded at
  -0.023 at best, a seventh of the 0.16 gap to the reals, and it costs +0.13 pixel_ens. 100 steps is a tie on KID
  within ±0.010. So the deploy draw stays at 50 steps, CFG 3. The sweep found no free lever on coherence.
* **The palette finish is the pixel-fidelity fix and costs at most +0.025 KID.** It moves named by -0.198 and the
  pixel critic by -0.101.

The deploy path is therefore **50 steps, CFG 3, plus the palette finish, at about 1.2 s per image**. The two-stage
draw (TWO = 0.5 / 0.7 / 0.85) is running next.

**The two-stage draw buys nothing** (w3, TWO = 0.5 / 0.7 / 0.85, paired against w3_r):

| TWO | s/image | pixel_ens | KID |
|---|---|---|---|
| 0.5 | 0.84 | +0.206 [+0.149, +0.261] | +0.008 [-0.014, +0.026] |
| 0.7 | 1.09 | +0.107 [+0.055, +0.158] | +0.007 [-0.013, +0.023] |
| 0.85 | 1.31 | +0.031 [-0.018, +0.079] | +0.001 [-0.015, +0.017] |

A half-size layout is no more coherent than a full-size one, so the gap is not a size the student can hold. The
NEAREST-enlarged blocks survive renoising at the lower TWO and cost the pixel critic. Dropped.
