# § 14ey. The VISReg vector appended to the heads: +.0018 on pixel, nothing else; the heads stay on SigLIP2 (2026-09-26/27)


Entry 98's heads gate. `visreg/runs/main/step-0070600.pt` (sha256
`0247f117e7853fc0…`) embedded 19,575 labelled rows (`probes/visreg_gate.py`):
11,817 from the cache, 1,252 from derived files, 6,506 from originals put
through `clean.restore` in memory, so an uncleaned original could not carry the
reject label by its route. 2 errored. 11s of card at 97% / 191 W.

Entry 51's harness (`probes/multitask.py --rows --extra visreg_gate.npz`),
restricted to the 13,482 rows with both vectors before the folds are drawn
(reject 6,257 / 2,359 yes - the non-sheet subset, since 5,016 positives lost
their files), three seeds, paired over folds
(`probes/multitask_compare.py`). Append minus SigLIP2 alone, same arm:

| task | SigLIP2 best arm | lgbm | stack | best CI clear of zero |
|---|---|---|---|---|
| reject (AUC) | .9631 lgbm | +.0004 [-.0061, +.0076] | +.0039 [-.0030, +.0119] | mlp +.0144 [+.0035, +.0283], to .9636 |
| pixel (AUC) | .9635 stack | **+.0018 [+.0006, +.0030]** | +.0010 [-.0002, +.0022] | lgbm, to .9642 |
| kind (bal. acc.) | .5604 stack | +.0044 [-.0123, +.0218] | +.0004 [-.0168, +.0176] | none |
| outline (acc.) | .7589 solo | +.0151 [-.0490, +.0735] | -.0056 [-.0659, +.0527] | none |
| viewpoint (acc.) | .6872 base | -.0073 [-.0455, +.0279] | -.0044 [-.0441, +.0353] | none |
| dither (acc.) | .8218 lgbm | +.0067 [-.0163, +.0284] | +.0163 [-.0072, +.0389] | solo +.0355, to .7954 |
| edges (acc.) | .6127 stack | +.0096 [-.0252, +.0461] | +.0087 [-.0253, +.0453] | none |

Replace (`--replace`, the prompt cosines kept on SigLIP2) clears zero nowhere:
lgbm reject +.0043 [-.0026, +.0127], pixel +.0013 [-.0001, +.0027], kind
-.0089 [-.0283, +.0096].

**Read with the bounds.** Pixel's +.0018 passes entry 78's rule by the letter
and is +.0007 over the best arm that ships (stack .9635) - the size of a wider
LightGBM (§ 14df) and DINOv3-S (§ 14dh), neither adopted. The two other
intervals clear of zero are weak arms catching up to a shipped one. Reject is
bounded to ±.007 on 2,359 positives, 4x § 14dh's bound. Kind and the SEEN four
are blind at ±.02 to ±.07: nothing a representation adds could show there.

**What it means across sections.** This is the seventh representation change
inside ±.002 on these heads: § 14dh (DINOv3-S), § 14df (wider LightGBM),
§ 14dl (`emb_pixel_img`), § 14ep (alpha), § 14eo (pixel-correct input, -0.010),
§ 14cv and § 14bl (image-tower LoRAs, both lost). The heads are limited by
their labels, not their vector: kind moved 0.632 -> 0.708 on identical
features from one deck of labels (§ 4g). **Not adopted**: the heads stay on
SigLIP2 alone and entry 98 is retrieval only, where the same checkpoint is
+.037 [+.033, +.041] mAP@10 on held-out authors.
