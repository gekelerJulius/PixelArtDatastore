# The palette finish's Potts weight, refitted to the student's speckle (2026-10-26)

previous: [Autoguidance on g15_r: no arm helps SigLIP, which is what it was for
(2026-10-26)](17-autoguidance-on-g15-r-no-arm-helps-siglip-which-is.md) · part of [The student's training recipe,
reviewed before the 48-hour corpus run (2026-10-24)](../student-recipe-review.md) · next: [ADT-style adversarial
post-training: two collapses, both from the critic's heads
(2026-10-26)](19-adt-style-adversarial-post-training-two-collapses.md)

Deploy's Potts weight of 0.006 was fitted to Iris. On w2_r it leaves 7.9% of pixels whose colour matches none of their
four neighbours. Scene128's reals have 4.7% (quartiles 0.007 / 0.017 / 0.032), and the student's finished samples
have quartiles 0.026 / 0.037 / 0.071. The extra is visible as a contour speckle over flat skies. The k-means and nearest
step alone leaves 17%. Raising the weight to 0.024 brings the mean to 4.7%, and 0.048 brings it to 2.8%. Against the
pixel critic (`POTTS=` in `probes/student_pal.py`, chroma x0.8 kept):

| finish on w2_r | pixel_ens | SigLIP |
|---|---|---|
| raw | 0.706 [0.639, 0.767] | 0.996 |
| Potts 0.006 (deploy) | 0.605 [0.538, 0.673] | 0.996 |
| Potts 0.024 | 0.591 [0.525, 0.661] | 0.997 |
| Potts 0.048 | 0.583 [0.514, 0.654] | 0.997 |

The finish is -0.101 [-0.193, -0.011] against raw. Paired against 0.006, 0.024 is -0.013 [-0.051, +0.025] and 0.048
is -0.022 [-0.064, +0.018]. Both ties are bounded at about half of what the finish itself is worth. The critic is
nearly blind to this speckle, so the choice falls to the statistic and the eye: 0.024 is the default.
