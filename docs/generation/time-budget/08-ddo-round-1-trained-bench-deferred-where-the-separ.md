# DDO round 1 trained, bench deferred; where the separation lives (2026-10-26)

previous: [Iris KD as a high-t expert (2026-10-26): Iris adds a little, and the expert costs as
much](07-iris-kd-as-a-high-t-expert-2026-10-26-iris-adds-a.md) · part of [What a 10-minute budget per image changes, and
what it does not (2026-10-26)](../time-budget.md) · next: [The student's text encoder carries half of Iris's caption
information (2026-10-27)](09-the-student-s-text-encoder-carries-half-of-iris-s.md)

ddo1 (`scratchpad/ddo1.sh`) drew a pool of 2,048 w3 samples at CFG 1 (0.95 s each, 32 min), then trained 1 h from
w3 with DDO against frozen w3 (alpha 4, tau 1e-3, LR 3e-5, 600 s sqrt cooldown). The owner took the card back after
training, so its bench is `scratchpad/resume_ddo1.sh`, and nothing below is a quality result yet.

* **Held-out loss is untouched**: L@0.9 0.10242 → 0.10237, L@0.5 0.01975 → 0.01973. DDO did not cost likelihood.
* **The log has Iris round 2's saturation shape already in round 1.** Averaged per 1,200 steps, d_fake fell from
  -2.5 to -7.7 while d_real sat near -0.3. At those values the fake term's gradient weight per unit of error is
  4 σ(-7)/τ ≈ 3.6 and the real term's σ(0.3)/τ ≈ 570: about 150 to 1. After the first few hundred steps the round
  was mostly MSE on reals tethered to w3, which is what past-ddo.md found had nothing left to fix. The prediction
  is that ddo1 benches near w3.
* **The reading under test**: the student's samples are separable where pixel-level tells survive the noise (low t),
  the model wins the fake term there cheaply, and the high-t layout, which is the gap (89% of KID, the hybrid gate
  above), gets none of the signal. `probes/ddo_tbins.py` scores d and its real-vs-fake AUC per t on scene128 (reals
  against w3's deploy draws). If the AUC is high below t 0.6 and near chance above, the next arm is DDO with
  `T_FLOOR=0.6`, drawn `HI+LO@0.6` over w3. That needs no code: `sample_t` is shared. If d does separate at high
  t and the bench is still flat, DDO is not the lever on the student and the noisy-x_t discriminator is next.

**Iris's own draw is inside the budget.** No Iris draw was timed until now. chain_cfg's log does it: 128 scene128
draws (25 steps, CFG and STYLE_CFG, so three forwards a step, sizes 128-512) took about 34 min, **about 16 s per
image** including the load. Iris DDO at CFG 4.5 is the best generator measured on every axis (KID 0.033, pixel_ens
0.515, R@1 0.93) and is already within the ~1 min ideal. The Iris-layout hybrid would be ~10 s, but its pixel
critic is worse than either parent's (0.661). So draw time does not argue for the student. Training speed does,
which is the owner's reason for keeping it as the main line.

### ddo1 benched (2026-10-27): no KID, worse texture; the separation is at low t

`scratchpad/resume_ddo1.sh`, raw, 50 steps, CFG 3, paired against w3_r on scene128:

| ddo1 − w3_r | pixel_ens | SigLIP AUC | KID | recall | R@1 |
|---|---|---|---|---|---|
| | **+0.108 [+0.069, +0.149]** | -0.000 [-0.003, +0.002] | +0.001 [-0.012, +0.012] | -0.002 [-0.004, +0.000] | +0.000 [-0.086, +0.086] |

The prediction held on KID and prompt following, which tie, and was too kind on texture: the pixel critic is clearly
worse. `probes/ddo_tbins.py` (ddo1 against frozen w3, d per picture averaged over 4 noise draws, 128 reals against
w3's CFG-3 deploy draws):

| t | 0.1 | 0.3 | 0.5 | 0.6 | 0.7 | 0.8 | 0.9 | 0.95 |
|---|---|---|---|---|---|---|---|---|
| d_real | +2.12 | +0.50 | +0.17 | +0.05 | -0.08 | -0.32 | -0.33 | -0.13 |
| d_fake | -3.93 | -1.86 | -1.53 | -1.34 | -1.23 | -1.07 | -1.14 | -1.89 |
| AUC(d) | 0.966 | 0.945 | 0.922 | 0.851 | 0.819 | 0.692 | 0.627 | 0.648 |
| AUC(w3 err) | 0.529 | 0.519 | 0.538 | 0.547 | 0.554 | 0.564 | 0.572 | 0.581 |

* w3's own error barely tells its draws from reals at any t (0.52-0.58), so everything in AUC(d) is what the round
  learned. It learned the low-t tells best (0.97 at t 0.1) and the high-t ones least (0.63 at 0.9).
* Above t 0.7 d_real is **negative**: ddo1 is worse than w3 on reals there, and only more so on the fakes. At high t
  it learned to push the fakes away by getting worse in general, not by being more right about the reals.
* At low t d_real is +2.1: it got better on reals where the pixel tells live, and the draws' texture got worse.
  The likelihood-ratio critic at low t rewards matching the reals' per-pixel statistics under little noise, which is
  not what the pixel critic grades on a whole drawn picture.

**Next:** the same round squeezed to t in [0.6, 1] (`T_FLOOR=0.6`, `scratchpad/ddo_hi.sh`), drawn `HI+LO@0.6`
with w3 below, so the texture is w3's and the signal can only go to the layout. The comparison is w3_r and hi_re
(the reals-only high-t expert, which itself cost pixel +0.079 at its rewarmed 1e-4; this arm is 3e-5 without the
rewarm).

### ddo_hi benched (2026-10-27): ties the reals-only expert; fixed-pool DDO is closed on the student

`scratchpad/ddo_hi.sh`, 3,600 s at 3e-5 with every t in [0.6, 1], drawn `HI+LO@0.6` over w3, 50 steps, CFG 3:

| ddo_hi − | pixel_ens | SigLIP AUC | KID | recall | R@1 |
|---|---|---|---|---|---|
| w3_r | **+0.113 [+0.072, +0.155]** | -0.001 [-0.007, +0.002] | +0.012 [-0.002, +0.023] | -0.001 [-0.003, +0.001] | +0.047 [-0.047, +0.141] |
| hi_re | +0.034 [-0.009, +0.077] | -0.002 [-0.007, +0.002] | +0.001 [-0.016, +0.015] | +0.001 [-0.002, +0.005] | -0.055 [-0.141, +0.031] |

Against hi_re, the reals-only high-t expert, the DDO term buys nothing: KID is +0.001 within ±0.016, an eighth of the
0.123 that Iris's layout closes (0.172 → 0.049), and the pixel cost against w3 is the swap's own, which hi_re already
paid (+0.079).
The log says why, and it is the same shape as ddo1 and Iris's round 2: d_fake sat between -5 and -11 against
d_real near 0. At d_fake -9 the fake term's gradient is e^-9 ≈ 1e-4 of its unsaturated value, so the run was
reals-only flow loss tethered to w3. That is hi_re by another name, and it scored like it.

The cause is the pool rather than the critic. 2,048 fixed fakes from w3 can be told apart by learning those pictures,
and they never get harder as the net improves, so nothing makes the critic's win carry over to the net's own draws.
**Next for this line:** online rounds (`DDO_ROUND_S`: every few minutes the reference becomes the current net and
the pool is redrawn from it, the paper's multi-round DDO compressed from a day to minutes) with ADA's controller on
the critic's confidence (`DDO_P`: tau rises when mean s(-d_fake) passes the target, so the fake term never goes
flat). It runs after the encoder gate. If it is also flat, the noisy-x_t discriminator is next.
