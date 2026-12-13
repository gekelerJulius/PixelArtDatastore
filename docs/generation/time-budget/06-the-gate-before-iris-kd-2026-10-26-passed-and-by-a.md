# The gate before Iris KD (2026-10-26): passed, and by a wide margin

previous: [§ A measured on w3 (2026-10-26)](05-a-measured-on-w3-2026-10-26.md) · part of [What a 10-minute budget per
image changes, and what it does not (2026-10-26)](../time-budget.md) · next: [Iris KD as a high-t expert (2026-10-26):
Iris adds a little, and the expert costs as much](07-iris-kd-as-a-high-t-expert-2026-10-26-iris-adds-a.md)

`scratchpad/gate_hybrid.sh` takes the DDO Iris arm's scene128 draws (`s128_ddo_cfg4.5`, palette-finished, native
size), noises each to T_START, and lets w3 finish (`student_swap.py`'s START). This is SDEdit from Iris's final
image, not Iris's own trajectory cut at τ. At equal t the signal left is the same, and it needs no new Iris run.

| arm | KID | pixel_ens | SigLIP | recall | R@1 |
|---|---|---|---|---|---|
| w3_r | 0.172 | 0.631 | 0.996 | 0.173 | 0.484 |
| Iris DDO, CFG 4.5 | **0.033** | 0.515 | 0.869 | 0.690 | 0.930 |
| Iris to t 0.9, w3 finishes | 0.128 | 0.625 | 0.990 | 0.240 | 0.773 |
| Iris to t 0.8, w3 finishes | 0.093 | 0.616 | 0.983 | 0.352 | 0.867 |
| Iris to t 0.6, w3 finishes | **0.049** | 0.661 | 0.961 | 0.605 | 0.906 |

* With Iris's layout kept to t 0.6, w3 closes **89%** of the KID gap to Iris (0.172 → 0.049, against 0.033). Its
  prompt following goes from 0.48 to 0.91 R@1. The student's low-t half is close to sufficient. The gap is the
  high-t layout, and so is prompt following.
* What the student's own denoiser lacks at high t is small in x0 error. Its held-out L@0.9 is 0.1023, against
  Iris-LoRA's 0.0986 (bias.json), and L@0.7 is 0.0446 against 0.0416. Most of that error is posterior variance,
  and coherence lives in the part that is not. This is also why off-policy KD on reals' x_t, at w = 1, changed
  nothing in an hour (student-architecture.md, `all_kd2`). For the same x_t, Iris's unguided x0 and the real
  target share the same mean.
* The teacher that won here is the **DDO LoRA with CFG 4.5 and STYLE_CFG 9**, not the unguided tmu1 LoRA the
  first cache was made with. So the next KD cache uses the guided DDO teacher, at t >= 0.6 only.

**Next:** a guided DDO-Iris cache on 3,072 corpus images (biggest first, t in [0.6, 0.98]). Then a high-t expert
(`T_FLOOR=0.6`) fine-tuned for 1 h from w3 with KD_P 0.3, against the same expert on reals only, both drawn as
`HI+LO@0.6` with w3 below (`scratchpad/gate_kd.sh`). The control isolates what Iris adds over the specialisation
itself.
