# (d)'s gate: Iris's own tokens read less than DINO does (2026-10-22)

previous: [ADT, 2 h from W: nothing moved (2026-10-22)](07-adt-2-h-from-w-nothing-moved-2026-10-22.md) · part of [Past
DDO: what the critics read, what the literature adds, and the next steps per outcome](../past-ddo.md) · next: [(c)'s
gate: no frozen encoder's head is aimed at SigLIP's gap
(2026-10-22)](09-c-s-gate-no-frozen-encoder-s-head-is-aimed-at-sigl.md)

`probes/iris_c2st.py` is `dino_c2st.py` with (d)'s backbone in DINO's place. It takes Iris's base
weights with the caption's real tokens in the trunk, noises the image to t, mean-pools the image
tokens at blocks 8/16/24, and puts a linear probe on top. It runs on the same 256 W fakes and their reals:

| t | AUC | rho with SigLIP: all / fakes / reals |
|---|---|---|
| 0.1 | 0.931 [0.909, 0.951] | +0.55 / +0.13 / +0.16 |
| 0.3 | 0.906 [0.880, 0.931] | +0.54 / +0.13 / +0.19 |
| 0.5 | 0.885 [0.855, 0.912] | +0.50 / +0.14 / +0.10 |
| DINOv2-S | 0.964 [0.950, 0.976] | +0.67 / +0.29 / +0.40 |

The bar was DINO on both counts, and Iris misses both. Its best AUC sits below DINO's CI. Within
the fakes its ranking shares half as much with SigLIP's (+0.13 against +0.29), and that within-fake
rank is what a critic trains the generator on. The model's own features carry the caption, so they
are best placed to judge "drawn as asked", which is not where SigLIP's gap is. **BBC (TODO 170(d))
is not booked.** FAIL's ordering, with the model's own critic first, was measured on ImageNet SiT,
where the generator's features are its strongest; a pixel-space 3B model fine-tuned at K = 4 is
not that case.
