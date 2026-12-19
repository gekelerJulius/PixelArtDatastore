# bench256: the n = 64 pass did not repeat (2026-10-22)

previous: [What the literature changes](03-what-the-literature-changes.md) · part of [Past DDO: what the critics read,
what the literature adds, and the next steps per outcome](../past-ddo.md) · next: [Round 2, and why it bought
nothing](05-round-2-and-why-it-bought-nothing.md)

`b256_r1_style6` is round 1, CFG 3, `STYLE_CFG` 6, Potts, x0.8, the best arm on the 64 bench, and it was
sampled on all 256 prompts (the held 64 reused bit for bit):

| row | bench256 | floor at n = 256 |
|---|---|---|
| pixel C2ST | 0.614 [0.568, 0.661] | 0.430 [0.381, 0.479] |
| SigLIP C2ST | 0.850 [0.815, 0.882] | 0.475 [0.427, 0.528] |
| named stats | 0.802 [0.764, 0.841] | |
| PRDC precision / recall / coverage | 0.832 / **0.692** / 0.438 | 0.826 / 0.829 [0.798, 0.849] / 0.456 [0.420, 0.489] |
| R@1, memorisation gap | 0.883, -0.0112 [-0.0286, +0.0076] | reals 0.816 |

**Why the 64 bench lied, in two parts.** The held 64 alone read SigLIP 0.448; the drawn 192, 0.842. Random
64-subsets of the drawn 192 read 0.68-0.76 and 128-subsets 0.75-0.82 (`probes/c2st_power.py`). A
linear probe on 1152 dims gains power steeply with n, and every arm since round 1 was picked on the same
64, so the best of a dozen draws with SE ~0.05 sits low. Every "tie" on the 64 bench is a tie within noise
on an underpowered test, and none of them is evidence. The literature agreed before we measured it: a frozen CLIP linear
probe is a
standard fake detector from a handful of pairs ([Ojha et al. 2023](https://arxiv.org/abs/2302.10174);
[Cozzolino et al.
2024](https://openaccess.thecvf.com/content/CVPR2024W/WMF/papers/Cozzolino_Raising_the_Bar_of_AI-generated_Image_Detection_with_CLIP_CVPRW_2024_paper.pdf)).

**It is the samples, not the pipeline.** Reals sent down the fakes' embed path score 0.508 [0.459, 0.555]
against the stored reals, and the floor reads 0.475 (`probes/embed_path_ctl.py`).

**What SigLIP reads is not a pixel statistic.** Its held-out score correlates with no named stat beyond
|rho| 0.23 (hf). The fakest fakes are human portraits with photographic faces, and human prompts read
0.922 alone against 0.838 for the rest, so the gap is broad. Recall at 0.69 says the guided samples are
narrower than the reals. The named-stats gap is texture: more edge (0.237 against 0.194), more isolated
pixels (0.055 against 0.038), less dither and hf. Merging near-duplicate palette colours fixes pal_gap and
dither but moves named stats only 0.803 -> 0.781.

**What follows.** The sampler arms cannot close a 0.85. The gap sits where detail-without-a-fight put
the detail loss, between the network and its own sampling trajectory, and DDO round 2 at tau 5e-3, then
TODO 170 (discriminator guidance, ADT), are the levers aimed there. From here no decision is read off the
held 64. Arms are screened on 128 of the drawn 192, and the held 64 are scored once, on a candidate.
