# v3 hour 1 (2026-11-09): the averaged pixel pull is the wrong direction; the line is closed

previous: [The recipe the probes converge on (2026-11-08)](02-the-recipe-the-probes-converge-on-2026-11-08.md) · part 3
of [189. A critic-trained student whose gradient survives the snap: what it needs, and the
options](../189-snap-aware-critic-training.md)

Columns: pixel_ens, siglip, kid, named, R@1, cos.

| | pixel | siglip | kid | named | R@1 | cos |
|---|---|---|---|---|---|---|
| finished vs sduo4_h2g | +0.226 [+0.172, +0.281] | +0.018 | +0.112 [+0.099, +0.128] | +0.086 | -0.133 [-0.219, -0.054] | -0.014 |
| raw vs sduo4_h2_raw | +0.116 [+0.054, +0.178] | +0.003 | +0.113 [+0.096, +0.133] | +0.001 | -0.156 [-0.242, -0.078] | -0.018 |
| raw vs v1c_h1_raw | +0.176 [+0.114, +0.235] | +0.004 | +0.099 | +0.000 | -0.094 | -0.015 |

By eye (`v3_h1_cmp.png`):
- Every image drifted to a pink/peach cast.
- Horizontal banding: the forest path turned into stripes, and there are scanlines over the snow.
- The robot turned into a red-and-pink cartoon.
- The nebula turned into uniform white speckle.

**Reading.** lam rescales the applied vector to 0.3x the flow norm in both v1c and v3, so the pull's size was the same.
The only difference is that v3's pull is the critic's *consistent* direction, not mostly noise.

**That consistent direction is a global colour and stripe shift.** It is the cheapest thing that moves a winning
critic's logit (it sat at acc 0.90-0.92 all hour). It is not a step toward the data. v1c's small raw gain came from the
noise, which acted as a weak random perturbation. It did not come from the critic's knowledge.

**This closes the generator-gradient route for todo/189:**
- Noisy, the pull is a random walk: v1b, v1c, v2.
- Averaged, it is a systematic drift: v3.
- Neither beats sduo4/h2, which stays the best student.

Whatever the critics know has to reach the generator some other way than their input gradient: as a rejection or
selection signal, or as a target the flow loss regresses to.
