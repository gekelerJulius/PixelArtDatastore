# § 14js. A categorical head on Iris-3B's frozen body loses structure to the stock MSE head at every t, after 90 minutes of training (2026-10-20)

Gate 3 of [the first approach](../../generation/first-approach.md). The
question: does a CE head read exact colours off Iris's body better than
Iris's own MSE head does, before any LoRA is trained?

**Setup.** `probes/iris_head.py`. 8,526 centred 128² native crops come from
gated, live, lossless rows with `pref_pred` ≥ 3.5, composited onto a key
colour. 8,270 train the head and 256 are held out. The crops are shown at
k = 4 (512²) to Iris-3B, which runs frozen in bf16 with the empty prompt.

* **Head:** the last block's tokens go through a Linear to 4×4 art pixels
  × 256. The 4×4 block mean of x_t is added through Linear(3, 256). Then a
  GELU and 256 → 3 × 256 logits, trained by CE in fp32.
* **Training:** uniform t, flips and right-angle turns, batch 8, AdamW at
  1e-3, 5,400 s of training (3,698 steps, 3.6 passes).
* **Rate:** 1.46 s/step (5.5 img/s), with the card at 100%, 197-199 W and
  9.2 GB. The crop cache took 348 s on 12 E-cores.
* **Eval:** at fixed t and fixed noise, both heads read from the same
  forward. The stock answer is x0 = x_t − t·v, block-medianed and rounded.
  *structure* snaps both outputs to the crop's true palette, the oracle
  reading of § 14jq, which is generous to the stock head. CIs are paired
  bootstraps over the 256 crops.

| t | CE exact | stock exact | Δ exact [95% CI] | CE structure | stock structure | Δ structure [95% CI] | colours CE / stock / truth (median) |
|---|---|---|---|---|---|---|---|
| 0.02 | 0.251 | 0.096 | +0.156 [+0.120, +0.193] | 0.681 | 0.905 | **−0.224 [−0.251, −0.199]** | 510 / 1,740 / 28 |
| 0.05 | 0.252 | 0.079 | +0.173 [+0.139, +0.209] | 0.682 | 0.880 | −0.198 [−0.223, −0.175] | 518 / 3,514 / 28 |
| 0.10 | 0.253 | 0.100 | +0.154 [+0.124, +0.187] | 0.684 | 0.861 | −0.177 [−0.199, −0.157] | 520 / 4,272 / 28 |
| 0.20 | 0.256 | 0.103 | +0.153 [+0.125, +0.182] | 0.682 | 0.830 | −0.149 [−0.168, −0.131] | 534 / 5,095 / 28 |
| 0.30 | 0.257 | 0.081 | +0.176 [+0.145, +0.208] | 0.675 | 0.801 | −0.126 [−0.144, −0.110] | 558 / 5,653 / 28 |
| 0.50 | 0.256 | 0.045 | +0.211 [+0.178, +0.247] | 0.650 | 0.732 | −0.082 [−0.097, −0.068] | 599 / 7,028 / 28 |

**The exact-colour win is hollow.** CE exact sits at 0.25 at every t, and
it was already there at the 90 s smoke run and at both 30-minute evals.
That is less than painting every pixel with the crop's most common colour
would score (mean share 0.443, median 0.398). The stock head's exact score
is low because rounding a regression rarely lands on the 8-bit value. It
does not mean the stock head is wrong: snapped to the palette, it is right
0.73-0.91 of the time.

**Structure is the gate, and CE loses it at every t.** The loss is −0.224
at t = 0.02 and −0.082 at 0.5. CE was still climbing: at t = 0.1 it read
0.598 → 0.651 → 0.684 across the three evals, and the loss was 2.7-3.9 nats
per channel against 5.5 for uniform. The last half hour closed 0.033 of a
0.177 gap, so another few hours would not reach the stock head. CE also
emits 510-600 colours per crop against the truth's 28. It has not learnt to
commit to a palette.

**Reading it.** The gate's kill condition ("CE no better at low t") is met
as written. The likely cause is that the frozen body's last-block tokens
are features for predicting v, and a two-layer readout cannot turn them into
exact colours. The stock head gets its precision from the body's own final
layer, which was trained for that output. So this probe says a head alone
is not enough. It does not say that CE trained jointly with LoRA loses to
MSE with the same LoRA, which is the comparison the recipe rests on.

**Text.** Text encoding stays chunked (§ 14jr). The empty prompt was
enough for this probe, and nothing here argues for caching.
