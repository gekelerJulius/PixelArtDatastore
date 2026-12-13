# ADT-style adversarial post-training: two collapses, both from the critic's heads (2026-10-26)

previous: [The palette finish's Potts weight, refitted to the student's speckle
(2026-10-26)](18-the-palette-finish-s-potts-weight-refitted-to-the.md) · part of [The student's training recipe,
reviewed before the 48-hour corpus run (2026-10-24)](../student-recipe-review.md) · next: [DMD2 with Iris as the real
score: it moves the samples, toward Iris's saturation
(2026-10-26)](20-dmd2-with-iris-as-the-real-score-it-moves-the-samp.md)

`ADV=1` (`probes/student.py`, `scratchpad/chain_adv.sh`) samples a sub-batch along the 16-step deploy path at CFG 3.
Each sample starts image-to-image from a point drawn uniformly on that path, and the gradient reaches one step through
detached carries (ADT, 2504.11423). Frozen DINOv3-B is the critic, with a head on each of layers 3, 6, 9 and 12, a
hinge loss, and the flow loss kept. Both runs started from w2 and were benched at 16 steps against w2 at 16 steps:

| run | what changed | train | pixel_ens | SigLIP |
|---|---|---|---|---|
| w2_16 | - | - | 0.770 [0.708, 0.826] | 0.998 |
| adv1 | loss weight 0.1 | 1 h | 0.999 [0.998, 1.000] | 1.000 |
| adv2 | grad-norm ratio 0.1 | 30 min | 0.920 [0.883, 0.951] | 1.000 |

adv1's samples collapsed to orange and blue vertical stripes. The logged ratio explained it: the adversarial gradient
was about 960x the flow loss's, so a weight of 0.1 still left it 96x larger, and clipping the sum to norm 1 handed it
every step. adv2 held it at a tenth of the flow gradient (VQGAN's adaptive weight). Its samples lost their detail
instead: smooth blobs under a regular dot lattice on DINOv3's 16 px patch grid, which is the classic adversarial
pattern for a ViT. The held-out loss did not move in either run (0.1365 -> 0.1382 and 0.1365). The damage is on the
CFG 3 path, which the flow loss never sees, so it gives no warning.

In both runs the discriminator separated every real from every fake within 100 steps and stayed there (hinge loss 0).
Its gradient then points at whatever moves DINOv3's features, not at a better picture. The heads were bare MLPs on raw
hidden states. Intermediate ViT layers carry a few channels of huge magnitude, which a small head can separate on
trivially, and that is also where a 960x gradient comes from. Projected GAN and StyleGAN-T normalise both sides: the
features in, and the heads with spectral norm. adv3 adds both and changes nothing else.

**adv3 and the control: it is the signal, not the plumbing.** adv3 added LayerNorm and spectral norm to the heads.
That cut the logged ratio from about 960 to between 7 and 108. But the discriminator still sat at hinge loss 0 for
most of the run, and the bench did not move: 0.924 [0.886, 0.955], +0.154 [+0.111, +0.199] against w2_16. adv0 is the
same run with `ADV_W=0`: every line of the ADV code runs and the critic trains, but no adversarial gradient reaches
the student. It came out at 0.803 [0.747, 0.857], +0.033 [+0.008, +0.058] against w2_16, so 30 min at 3e-5 off the
trunk's last weights costs a little on its own. The adversarial gradient costs about 0.12 more than that. A frozen
feature critic that separates every sample from the first hundred steps cannot pull this student toward the reals.
Its gradient is a feature-space exploit. ADT starts from a model whose samples are already close to the data, and
ours separate at SigLIP 0.996. The teacher has to judge the student's own samples by score, not by a classifier, which
is DMD2. ADV stays in the code, off by default.
