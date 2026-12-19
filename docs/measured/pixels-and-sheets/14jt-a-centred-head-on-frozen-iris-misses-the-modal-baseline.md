# § 14jt. A head centred on Iris's own answer still misses the modal-colour baseline on the frozen body, and MSE + LoRA leads it on the partition at every t (2026-10-20)

Gate 3b of [the first approach](../../generation/first-approach.md), the
reread § 14js asked for. `probes/iris_lora.py`, with the same 8,526 crops,
256 held-out crops, k = 4 and empty prompt as § 14js.

**The head.** § 14js's head was built to lose (no timestep, block-24
tokens, weights that could not reach the slope between adjacent levels).
This one is centred on the stock answer instead. Each channel is a
discretised logistic over the 256 levels, centred on Iris's own
x0 = x_t − t·v block mean, with log scale a + b·log t fitted to the stock
error before training (log s = −2.610 + 0.780 log t). On top come logits
from the pixel stage's last hidden state, whose last layer starts at zero.
At step 0 its argmax is the rounded stock answer.

**Arms.**
* `mse`: LoRA r = 64 on every block Linear, Iris's own loss, 3,000 steps
  (3,912 s). Read as x0 block-medianed and rounded.
* `head`: the kill-gate. The body is frozen and only the head trains, by
  CE, for 900 s (2,510 steps at batch 2, card 100%, ~199 W, 10.9 GB). It
  had to beat 0.443 raw exact at t = 0.1, the score of painting every pixel
  with the crop's most common colour, before `ce` (LoRA + head, MSE + λ CE)
  was booked.

**The partition metric was fixed first.** The owner's win rule cuts both
arms to the truth's colour count and scores the partition that leaves.
The first form median-cut straight to the count and measured the output's
noise, not its drawing: the truth itself plus σ = 1 noise scored 0.467
against 0.983 clean, and 0.401 at σ = 2. k-means++ seeding fails the same
way (0.575 at σ = 2), because the seeds land inside the large noisy
background cloud. The metric now median-cuts to 256 groups, then merges the
closest groups by single linkage down to the count. The truth plus σ = 2
keeps 0.992 / 0.955 / 0.917 / 0.757 on crops of < 16 / 16–32 / 32–64 /
64–256 colours. Crops over 256 colours (25 of 256, up to 10,089) are cut to
256 for both arms (`tests/test_probe_iris_lora.py`). Under the old metric
`mse` read 0.538 at t = 0.1. Under the new one it reads 0.842.

| t | head exact, step 0 → 900 s | mse exact | Δ exact head − mse [95% CI] | head partition, step 0 → 900 s | mse partition | Δ partition head − mse [95% CI] |
|---|---|---|---|---|---|---|
| 0.02 | 0.177 → 0.287 | 0.247 | +0.041 [+0.015, +0.067] | 0.883 → 0.879 | 0.887 | −0.008 [−0.013, −0.004] |
| 0.05 | 0.169 → 0.267 | 0.276 | −0.008 [−0.037, +0.021] | 0.851 → 0.843 | 0.867 | −0.024 [−0.031, −0.017] |
| 0.10 | 0.254 → **0.277** | 0.258 | +0.018 [−0.008, +0.046] | 0.814 → 0.804 | 0.842 | −0.037 [−0.045, −0.029] |
| 0.20 | 0.259 → 0.271 | 0.191 | +0.080 [+0.049, +0.111] | 0.761 → 0.755 | 0.806 | −0.051 [−0.061, −0.041] |
| 0.30 | 0.254 → 0.266 | 0.153 | +0.113 [+0.084, +0.142] | 0.718 → 0.701 | 0.776 | −0.075 [−0.089, −0.063] |
| 0.50 | 0.245 → 0.259 | 0.095 | +0.164 [+0.134, +0.195] | 0.649 → 0.634 | 0.721 | −0.087 [−0.101, −0.073] |

Colours per crop (median, truth 28) at t = 0.1: head 3,875 → 2,894, mse
2,595.

**The kill-gate fails: 0.277 against 0.443.** Fifteen minutes of CE moved
raw exact by +0.023 at t = 0.1 and the partition by −0.010. The head's
exact lead over `mse` at t ≥ 0.2 is real, but it is the lead of a readout
that rounds to an 8-bit level over one that rounds a regression. It sits
under the modal baseline at every t, and the partition, the metric the win
rule reads, falls at every t while it trains.

**What the comparison carries.** `mse` has a trained body and the head
does not, so the partition gap mixes two things. One is LoRA's own gain:
the stock head at step 0 against `mse`, +0.028 at t = 0.1. The other is
what the CE readout costs on a frozen body: −0.010 over its own step 0. Both
point the same way. Neither probe asks whether CE *through* LoRA (the `ce`
arm) helps, and that arm was not run, as the gate specified.

**Reading it.** Twice now, a CE readout on Iris's frozen features finds
nothing the stock head lacks. The second time, the head started from the
stock answer and had a timestep and the per-pixel stage. The noise
argument says why exact 8-bit values are out of reach at t = 0.1: x_t's
noise is 0.1 on a [−1, 1] scale, ~12.8 levels per display pixel and ~3.2
after the 4×4 block mean. A readout can only land on the exact level if
the body knows the palette, and a frozen body does not. That is the
argument for gate 4's palette arm (a pointer into a given palette), which
does not need an exact level. It was chained behind this gate because it
reads through the same head.
