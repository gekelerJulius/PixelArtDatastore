# ADT, 2 h from W: nothing moved (2026-10-22)

previous: [Round 2 at tau 5e-3, and the end of DDO self-play](06-round-2-at-tau-5e-3-and-the-end-of-ddo-self-play.md) ·
part of [Past DDO: what the critics read, what the literature adds, and the next steps per outcome](../past-ddo.md) ·
next: [(d)'s gate: Iris's own tokens read less than DINO does
(2026-10-22)](08-d-s-gate-iris-s-own-tokens-read-less-than-dino-doe.md)

2,723 steps, about 1,100 of them generator steps (after 500 critic-only steps, every second
step), with the adversarial gradient at half the MSE gradient's norm throughout. On drawn128
against W:

| | W | ADT |
|---|---|---|
| SigLIP C2ST | 0.827 [0.773, 0.875] | 0.827 [0.775, 0.874] |
| pixel C2ST | 0.603 | 0.593 [0.524, 0.660] |
| named-stats | 0.799 | 0.796 [0.735, 0.847] |
| recall (floor 0.833) | 0.725 | 0.693 |
| dither rho / fake median (real 0.0052) | +0.40 / 0.0015 | +0.44 / 0.0012 |

Held-out flow loss was flat, so the run cost nothing and bought nothing. The critic is why:
its running token accuracy sat at 0.58-0.61 for the whole run and `g_adv` changed sign from
one logged step to the next. A batch-1 critic trained online never found what an offline linear
probe on the same features finds at 0.964 on 256 finished samples. FAIL (arXiv 2602.12155)
reports the same ordering for pathwise generator updates: a frozen vision-foundation-model
critic (DINOv3-B) was the weakest, and a critic on the flow model's own backbone (heads on its
intermediate features, text-conditioned) the strongest. The run had one OOM at 5,268 s on a
148 px image, which lost 1,664 s back to the checkpoint; a step that OOMs is now skipped.
