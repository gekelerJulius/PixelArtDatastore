# The headroom

part of [What a 10-minute budget per image changes, and what it does not (2026-10-26)](../time-budget.md) · next: [What
the budget does not change](02-what-the-budget-does-not-change.md)

The student's deploy draw today is 50 steps with CFG, about 100 forwards. The training rate at 512² is 7.3
scenes/s with TREAD (§ 14kc). A forward is roughly a third of a train step, and TREAD is worth 1.32x, so the
estimate is about 16 forwards/s at 512², or **5-6 s per 512² image**. That is an estimate from the training rate, not
a measurement, and the first card window after w3 times it. The 10-minute budget is about **100x** that.
Iris, at 70-105x the student per native pixel, would also fit, so the student was never needed for inference
speed. It is the line we develop because it is fast to *train*.
