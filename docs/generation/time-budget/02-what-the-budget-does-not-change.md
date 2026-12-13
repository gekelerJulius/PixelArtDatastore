# What the budget does not change

previous: [The headroom](01-the-headroom.md) · part of [What a 10-minute budget per image changes, and what it does not
(2026-10-26)](../time-budget.md) · next: [What it changes](03-what-it-changes.md)

**1. The gap is in the model, not in the draw.** SigLIP's AUC is 0.996-1.000 for every student arm, and the gap is
object coherence. It grows with native size: the 496 px and 368x240 samples are paint with no objects in them
(student-recipe-review.md). On Iris, best-of-4 picked by SigLIP *itself* only reached 0.754 against 0.820 (past-ddo.md):
most of the gap is in every seed. No amount of selection makes a sample indistinguishable when the critic separates
every seed. Inference compute is a finisher. It is not the fix.

**2. A bigger student is not the lever at our training budget.** Liang et al.'s DiT scaling laws
([2410.08184](https://arxiv.org/abs/2410.08184), eq. 7-8) fit the compute-optimal model size as
N_opt = 0.0009 · C^0.568 and data as D_opt = 186.9 · C^0.432.

Our compute:
* The trunk runs at 1.67 real Mpx/s, which is 26k patch-8 tokens/s.
* At 6·N·T that is about 1.5e13 FLOP/s.
* Over 82k s of train time, that is **C ≈ 1.2e18**.

What the fit says:
* At that budget, the compute-optimal model is about **17M** parameters.
* For 97M to be optimal takes about 2.6e19, or **20 days** of card.
* For 200M, about 9e19, or **72 days**.

By the same fit, the student has seen about 22 tokens per parameter, against roughly 700 at the optimum. It is
short of data and steps, not of parameters, which agrees with "keep training while it improves". The 10-minute
budget lifts the cap on inference size, but training compute binds first.

These numbers are an order of magnitude, not a prediction:
* The fit is ImageNet loss, and our yardstick is SigLIP KID.
* 6·N·T ignores attention and the DeCo decoder, and TREAD's dropped tokens.
* The DiT paper's own finding (bigger models reach a given FID with less compute) leans the other way.
