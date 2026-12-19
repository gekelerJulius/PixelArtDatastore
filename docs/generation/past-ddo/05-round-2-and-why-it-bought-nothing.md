# Round 2, and why it bought nothing

previous: [bench256: the n = 64 pass did not repeat
(2026-10-22)](04-bench256-the-n-64-pass-did-not-repeat-2026-10-22.md) · part of [Past DDO: what the critics read, what
the literature adds, and the next steps per outcome](../past-ddo.md) · next: [Round 2 at tau 5e-3, and the end of DDO
self-play](06-round-2-at-tau-5e-3-and-the-end-of-ddo-self-play.md)

Round 2 (chain-u: WARM and reference = round 1, 512 round-1 CFG 1 fakes, 1 h) is no better
than round 1. CFG 3 `pal` on the 64 bench:

| | raw | x0.9 | x0.8 | round 1 x0.8 |
|---|---|---|---|---|
| pixel | 0.715 | 0.608 | 0.524 [0.419, 0.623] | 0.467 |
| SigLIP | 0.572 | 0.540 | 0.527 | 0.500 |

The large-canvas foreground edge fell back to 0.167 (round 1: 0.245, real 0.264). R@1 is
0.969. Named-stats is 0.828. **W stays round 1.**

`probes/ddo_check.py` (step 3) says why, and memorisation is not the reason:

| set | d (EMA, all t) | share d > 0 |
|---|---|---|
| real_train | -0.18 [-0.27, -0.11] | 0.26 |
| real_held | -0.15 [-0.21, -0.08] | 0.22 |
| fake_train | -4.73 [-5.28, -4.23] | 0.00 |
| fake_held | -4.11 [-4.63, -3.63] | 0.02 |

- **The fakes were not memorised.** Fakes no round trained on carry 87% of the trained ones'
  d, so 512 fakes taught "what a round-1 sample is" and not those 512 images.
- **Reals got slightly *less* likely than under round 1.** The training log explains it. Live
  d_fake averaged -12 to -13 (round 1: -5 to -7), so at DDO_TAU 1e-3 the fake term's
  gradient per unit of error was 4 s(-12)/tau ~ 0.02. The real term's (d_real ~ -1 live) was
  s(1)/tau ~ 730. After its first few hundred steps, round 2 was MSE on reals tethered to
  round 1, and chain-r already showed that MSE on reals has nothing left to fix.
- **The fix was supposed to be tau, not more fakes.** About 5e-3 was meant to keep d_fake
  O(1). It did not (next section).
