# The student's text encoder carries half of Iris's caption information (2026-10-27)

previous: [DDO round 1 trained, bench deferred; where the separation lives
(2026-10-26)](08-ddo-round-1-trained-bench-deferred-where-the-separ.md) · part of [What a 10-minute budget per image
changes, and what it does not (2026-10-26)](../time-budget.md) · next: [The gradient noise scale (2026-10-27): the
layout is learned at 1% signal per step](10-the-gradient-noise-scale-2026-10-27-the-layout-is.md)

The Iris-layout hybrid put the student's prompt-following gap at high t, where only the text says what goes where
(R@1 0.48 → 0.91). `probes/text_probe.py` asks the encoders directly, on CPU: 3,000 live, gated, qwen3-vl-captioned
rows, each encoder's caption states mean-pooled, a ridge (alpha by CV) to the image's stored SigLIP2 vector, and
retrieval of the right image among the 1,000 held out. Paired bootstrap against the student's own features:

| features | width | R@1 | R@5 | dR@1 vs student [95% CI] |
|---|---|---|---|---|
| student: 0.6B L14+L21, layer-normed mean | 1,024 | 0.146 | 0.354 | |
| 0.6B best single layer (L10) | 1,024 | 0.217 | 0.435 | +0.071 [+0.053, +0.090] |
| 0.6B L28 | 1,024 | 0.196 | 0.422 | +0.050 [+0.031, +0.068] |
| Iris 4B L2 | 2,560 | 0.212 | 0.435 | +0.066 [+0.049, +0.086] |
| Iris 4B L32 (best) | 2,560 | 0.346 | 0.586 | +0.200 [+0.175, +0.226] |
| Iris 4B mean of its 12 layers | 2,560 | 0.332 | 0.580 | +0.186 [+0.161, +0.211] |
| Iris 4B L32, random projection to 1,024 | 1,024 | 0.328 | 0.570 | +0.182 [+0.157, +0.206] |

* **At equal width the 4B is +0.11 R@1 over the 0.6B's best layer and +0.18 over what the student reads.** The
  projection control takes the ridge's extra room away and costs only 0.018.
* The student's recipe is below most single layers of its own encoder. Averaging two layer-normed layers loses
  something a pooled linear read needs. This read is pooled and linear, and the DiT reads per-token states through
  attention, so the probe bounds information, not what the net makes of it. That is what the gate below is for.
* Every 0.6B layer is below the 4B's L11-L35. Choosing better 0.6B layers would close about a third of the gap.

**The gate** (`scratchpad/gate_enc.sh`, `TEXT_ENC=iris` / `ROWS_N` / `TXT_RESET` in `probes/student.py`): the first
150k corpus rows re-cached through the 4B (L32, layer-normed, fixed random projection to 1,024, so the net keeps its
shape and the full cache stays 145 GB). Two 1.5 h arms from w3 on those rows, with the text input layer
re-initialised in both, so neither keeps a head start. One reads the 4B, the control the 0.6B. The yardstick is R@1
and KID, paired against the control. If it passes, the full re-cache is ~3 h of card. The deploy cost is the 4B's
one forward per prompt (~8 GB, loaded then dropped before the draw), well inside the minute.

### The encoder gate (2026-10-27): the 4B ties the 0.6B in the net, so the re-cache is not booked

Both arms trained 1.5 h from w3 on the same 150k rows, with the text input re-initialised. Scored on `scene128`
with `bench.py --diff`, paired against the 0.6B control. The `cos` column is new: the image's SigLIP2 cosine to its
own prompt's text vector. It is continuous, so it bounds a tie that R@1's ±0.09 cannot.

| vs enc_q06 | pixel_ens | KID | R@1 | cos |
|---|---|---|---|---|
| enc_iris (4B L32, rp 1,024) | -0.009 [-0.049, +0.034] | -0.011 [-0.028, +0.008] | +0.000 [-0.086, +0.094] | +0.000 [-0.006, +0.005] |
| w3_r (no reset, all rows) | -0.027 [-0.062, +0.009] | -0.022 [-0.038, -0.004] | +0.047 [-0.047, +0.148] | +0.003 [-0.002, +0.008] |

* **Inside the net, the 4B is equivalent to the 0.6B within ±0.006 cos.** That is a tenth of the +0.057
  [+0.049, +0.065] cos that Iris's layout to t 0.6 buys over w3_r on the same scale (hyb0.6). The probe's +0.18 R@1 of
  extra caption information does not reach the picture. Either the DiT does not read it, or 1.5 h is too short to learn
  to. KID leans the 4B's way at a third of a bench's noise, which is not enough to book 3 h of card and 390 GB.
* Prompt following is also flat along w3's own training: w1_r → w3_r is +0.002 [-0.002, +0.007] cos. More of the
  same training does not close the layout gap. What does close it is a better high-t trajectory (Iris's, or a high-t
  expert), not a better caption read.

### Online DDO with a tau controller (2026-10-27): the controller runs away, and must

The owner asked whether DDO's too-easy critic could be balanced the way a GAN's is, by holding the critic back until
the generator catches up. `DDO_ROUND_S` refreshes the reference and the pool from the current net every 600 s.
`DDO_P` is ADA's controller: tau moves by exp(K (p - 0.7)) per step, where p = mean σ(-d_fake). There were two
runs off w3, ddo-on over all t and ddo-onhi at t ≥ 0.6. Both were stopped inside round 0:

| run | steps | tau | d_real | d_fake | grad norm |
|---|---|---|---|---|---|
| ddo-on (all t) | 0 → 1,600 | 1e-3 → 7.6e3 | -0.8 → -1.8 | -2.7 → -4.9 | 390 → 26 |
| ddo-onhi (t ≥ 0.6) | 0 → 1,400 | 1e-3 → 2.9e2 | +1.8 → -3.0 | -2.9 → -3.1 | 300 → 82 |

d is a per-image MSE difference over tau. So d near -3 at tau 290 means the net's error is about 870 above the
reference's, **on the reals as well as the fakes**. That is not a stronger critic. The net has learned to be wrong.
DDO's critic is the generator, and its fake term rewards a larger error on the fakes, which is free and unbounded.
While that term was saturated it was harmless (ddo1, ddo_hi). Once the controller woke it up, it won 4:1 over the
real term, and the net matched every rise in tau. GAN balancing assumes a critic whose strength is a separate
network's skill. DDO's strength is a scale the generator can grow without limit. **DDO is closed on the student**,
fixed-pool and online alike. The balanced-critic idea goes to a separate discriminator on noisy x_t (below).

### Discriminator guidance (2026-10-27): it buys texture the palette finish already buys, and costs layout

`probes/dg_gate.py` was the kill-gate for a separate x_t discriminator. On scene128, a logistic probe of w3's
mean-pooled block-12 features separates the reals from w3's deploy draws at a cross-fitted AUC of 0.81 at t 0.6 and
0.74 at t 0.95. DDO's likelihood ratio managed 0.63 at t 0.9. `probes/dg.py` fitted DG's heads (Kim et al.,
2211.17091), one linear head per t on the frozen w3 block 12. The fit used 2,048 corpus captions and w3's own deploy
draws of them, with scene128 never fitted on. Cross-fitted AUC ran from 0.94 at t 0.3 to 0.81 at t 0.95.
`student.generate(dg=)` adds W t²/(1-t) ∇ logit to the CFG x0, which is W ∇ log D/(1-D) on the score.
`student_swap.py` exposes it as `DG=W[:HEAD]`. It draws at 1.6-2.2 s per image against 1.18 s.

Paired against w3_r (`--diff`):

| arm | pixel_ens | KID | named | R@1 | cos |
|---|---|---|---|---|---|
| W 0.1, W 1 | ties | ties | ties | ties | ties |
| W 10, all t | -0.171 [-0.232, -0.113] | +0.035 [+0.020, +0.050] | | -0.102 | -0.008 |
| W 10, t < 0.6 only | +0.016 [-0.001, +0.033] | -0.007 [-0.012, -0.002] | +0.000 | +0.008 [-0.031, +0.047] | -0.000 |
| W 30, t < 0.6 only | +0.003 [-0.012, +0.018] | -0.008 [-0.017, +0.002] | +0.001 | -0.023 [-0.078, +0.024] | +0.000 |
| W 10, t ≥ 0.6 only | -0.156 [-0.212, -0.103] | +0.039 [+0.023, +0.052] | +0.005 | -0.102 [-0.195, -0.008] | -0.007 [-0.012, -0.002] |
| W 10, t ≥ 0.6, + palette finish, vs w3_pal | +0.008 [-0.065, +0.080] | +0.028 [+0.010, +0.043] | -0.060 [-0.109, -0.012] | -0.117 [-0.219, -0.016] | -0.006 [-0.011, -0.001] |

* **The whole effect is in the high band, and it comes from one head.** It improves the pixel critic and worsens
  KID, recall (0.17 → 0.09) and prompt following together. The low band ties at W 10 and 30, and its KID lean of
  -0.007 is a twentieth of the gap.
* **The pixel gain is the palette finish's gain, so it does not add on top of it.** Through the finish, DG ties w3_pal
  on the pixel critic and keeps every cost. What the head reads at high t is pixel texture that survives the noise,
  not layout. Its gradient pushes the draw toward reals' texture at the expense of content. The AUC was real, but it
  was the wrong signal.
* **DG is closed**, and so is DiffRS, which rejects on the same head. A SiDA-style training term with this
  discriminator would follow the same gradient. A layout discriminator would need features that ignore texture, for
  example on a NEAREST-downsampled x0. That is a new gate and has not been booked.
