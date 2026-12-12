# The trunk never stalled: the SigLIP probe was saturated (2026-10-26)

previous: [DMD2 with Iris as the real score: it moves the samples, toward Iris's saturation
(2026-10-26)](20-dmd2-with-iris-as-the-real-score-it-moves-the-samp.md) · part of [The student's training recipe,
reviewed before the 48-hour corpus run (2026-10-24)](../student-recipe-review.md) · next: [The train loop audited, and
the bench read whole (2026-10-26)](22-the-train-loop-audited-and-the-bench-read-whole-20.md)

bench.py's siglip column is a cross-validated linear probe on 128 fakes against 128 reals in 1,152 dims. Every
student arm sits at 0.996-1.000 on it, so it can only say "separable", never "closer". The w1/w2 "tie" that paused
the WSD-S chain was read off it and the pixel CNN. `probes/semgap.py` measures the distance instead: KID (cubic
polynomial MMD, unbiased) of an arm's SigLIP vectors against the bench's 2,048 reference reals. The bench's own
128 reals score -0.00, and the number has no ceiling. It is now a bench column, and `--diff` pairs it.

| arm | train h | KID x1000 |
|---|---|---|
| best_9h (EMA) | 8.0 | 0.24 [0.23, 0.28] |
| g15_r | 15.5 | 0.21 [0.19, 0.24] |
| cool_r | 16.5 | 0.19 [0.18, 0.22] |
| w1_r | 19.0 | 0.18 [0.17, 0.21] |
| w2_r | 22.5 | 0.16 [0.15, 0.18] |
| dmd1_r / dmd2_r (1 h DMD off w2) | | 0.25 / 0.26 |
| Iris k1 / k2 / tmu1 / DDO r1 | | 0.10 / 0.07 / 0.06 / 0.03 |

Paired against g15_r on the same prompts and noise, w2_r is -0.052 [-0.067, -0.035], and w1_r is -0.030
[-0.046, -0.013]. That is about -0.054 per doubling of train time. If the trend holds, the student reaches Iris k1
around 45 h and tmu1 after one or two more doublings. "Keep training" is the reading, and the chain resumes.

The same re-read changes the following verdicts.

* **DMD made the samples worse, not tied.** It lost 0.06-0.07 KID in one hour, consistent with the oversaturation
  the dumps showed. DMD on the student is closed: at our throughput (4,300 samples/h against SD1.5 DMD2's ~82M)
  it can only drift.
* **Autoguidance is worse** (ag9_2 / ag36_2 0.31, ag9_3 0.40, against g15_r's 0.21).
* **CFG: higher is better up to the highest tried.** On 54k it was CFG 1 0.35, 2 0.26, 2.5 0.24. On the 8k
  pretrain, CFG 4.5 was 0.37 against CFG 3's 0.40. Iris DDO goes 1.5 0.06 -> 2 0.04 -> 3+ 0.03. The student has
  never been benched above CFG 3 on the corpus trunk.
* **EMA is worth a lot early** (w8 0.35 raw -> 0.24 EMA; w54 0.29 -> 0.22). It is worth less after a cooldown
  (cool_r 0.19 against cool_e1 0.21).
* The pref mix (coolpref_r 0.18 against cool_r 0.19), the palette finish (w2_pal 0.16), the Potts weight and the
  hi/lo-t swaps all tie, so these verdicts stand.

The gap left is semantic, and it scales with native size. Across w2_16's prompts, the SigLIP decision rises with
side (rho 0.26), and the 496 px and 368x240 samples are paint with no objects in them. Iris holds those prompts
together. The accelerators with a measured multiplier at this model size are:

* **REG** ([arXiv 2507.01467](https://arxiv.org/abs/2507.01467)): one extra token, the noised class token of the
  REPA encoder, denoised jointly. On SiT-B/2 at 400K it is 15.2 FID against REPA's 24.4, and it adds under 0.5% of
  the FLOPs. Our REPA forward already computes DINOv3's CLS every step.
* **ReDi** ([arXiv 2504.16064](https://arxiv.org/abs/2504.16064)): PCA'd DINO patch features diffused jointly
  with the image, 6x faster convergence than REPA on SiT-XL.
* **PixelDiT2** ([arXiv 2609.24919](https://arxiv.org/abs/2609.24919)): frozen DINOv3 on x_t at every step,
  through spatial AdaLN. It is the largest gain of the three, but it adds an encoder pass to each of the 16 deploy
  steps.

REG is the cheapest of these, so it runs first, as a paired arm against the plain w3 cycle. Both arms start from
w2 and get the same train time, judged on KID.
