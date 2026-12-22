# DMD2 with Iris as the real score: it moves the samples, toward Iris's saturation (2026-10-26)

previous: [ADT-style adversarial post-training: two collapses, both from the critic's heads
(2026-10-26)](19-adt-style-adversarial-post-training-two-collapses.md) · part of [The student's training recipe,
reviewed before the 48-hour corpus run (2026-10-24)](../student-recipe-review.md) · next: [The trunk never stalled: the
SigLIP probe was saturated (2026-10-26)](21-the-trunk-never-stalled-the-siglip-probe-was-satur.md)

DMD2 ([arXiv 2405.14867](https://arxiv.org/abs/2405.14867)) replaces the classifier with two scores. Iris-LoRA
(`iris_scene_k2_tmu1`) is the real score, forward only, through the K = 2 bridge at CFG 3. A copy of the student is
the fake score, trained on the student's own 16-step CFG 3 samples at 5 updates per generator step. The generator's
gradient is (fake x0 - real x0), normalised as in DMD. It is mixed in at half the flow loss's gradient norm,
as ADV's was, and the flow loss stays on as the anchor (`DMD=1`, `scratchpad/chain_dmd.sh`). The kill-gate
(`probes/dmd_gate.py`) put Iris at 6.19 GB resident. With the student, the fake copy, CPU EMAs and activation
checkpointing, a step is 0.83 s at a 9-11 GB peak and 100% card.

dmd1, 1 h off w2 at 3e-5, against w2_16 (raw, 16 steps, CFG 3):

| | pixel_ens | SigLIP | recall | R@1 |
|---|---|---|---|---|
| w2_16 | 0.750 | 0.998 | 0.152 | 0.414 |
| dmd1_r | 0.793 | 0.999 | 0.099 | 0.336 |

The paired difference is +0.055 [-0.006, +0.116] on pixel and +0.001 on SigLIP. The ADV_W=0 control cost +0.033
for half an hour at the same LR, so on the critics DMD did nothing either way. The held-out loss did not move
(0.1365 -> 0.1365). The samples did change, though, and by more than any earlier post-training: more saturation and
contrast, posterised shading, and on one sample vertical stripes. Recall and R@1 fell, which is the mode-seeking
that DMD's reverse KL predicts. The saturation has a known source. Iris's own CFG 3 samples carry 1.4-1.5x the
reals' Oklab chroma, and saturation is what the pixel critic reads
([detail-without-a-fight](../detail-without-a-fight.md)), so a CFG 3 real score hands the student Iris's
overshoot. DDO's LoRA is the one whose optimum is the data at low guidance. dmd2 uses it as the real score at
CFG 1.5 and changes nothing else.
