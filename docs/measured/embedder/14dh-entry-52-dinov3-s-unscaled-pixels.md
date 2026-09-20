# § 14dh. Entry 52: DINOv3-S on unscaled pixels, frozen or LoRA'd, is not worth a second tower (2026-09-15)


`probes/pixels_dino.py`. `dinov3-vits16` (21M) on a fixed 384x384 of the
cleaned file - a side over 384 centre-cropped, never downscaled; a smaller image
upscaled nearest-neighbour by an integer and padded - feature CLS beside mean
patch, 768 wide. Two arms on entry 51's labelled set and harness (§ 14df):

* **frozen**: the vector appended to entry 51's features, three seeds,
  `probes/multitask_compare.py multitask_dino_s16.json`;
* **LoRA**: peft all-linear with one output per task, *nested* so § 14cv's flaw
  cannot recur - outer GroupKFold(5) by shape, and inside each outer training
  side an inner GroupKFold(5) whose towers embed the rows they never saw. The
  stacked LightGBM trains on inner out-of-fold vectors and is scored on the
  outer tower's. 30 towers, one seed (the owner's call), `--score` pairing
  LightGBM over entry 51's features alone (`lgbm`), with the frozen vector
  (`frozen`), with the LoRA vector (`lora`), and the outer tower's own heads
  (`head`), against today's head (`base`).

**The frozen arm against the SigLIP2-only run** (three seeds): nothing clears
zero. reject +0.0007 [-0.0005, +0.0019] AUC; kind +0.0242 [-0.0051, +0.0533];
outline +0.0294 [-0.018, +0.078]; dither's single-task MLP +0.0201
[-0.0000, +0.0403]. Edges inside `reddit:PixelArt` 0.582 on 235 against a 0.570
majority.

**The nested LoRA run** (one seed, outer test rows):

| task | base | lgbm | frozen - base | lora - base | lora - frozen | head - base |
|---|---|---|---|---|---|---|
| reject (AUC) | 0.9857 | 0.9845 | +0.0009 [-0.0009, +0.0027] | -0.0003 [-0.0018, +0.0012] | -0.0012 [-0.0030, +0.0006] | **-0.0114 [-0.0155, -0.0072]** |
| pixel art (AUC) | 0.9903 | 0.9905 | **+0.0009 [+0.0003, +0.0015]** | +0.0005 [-0.0002, +0.0012] | -0.0004 [-0.0009, +0.0001] | **-0.0282 [-0.0319, -0.0247]** |
| kind (bal. acc.) | 0.7313 | 0.7001 | -0.0225 [-0.0583, +0.0158] | -0.0232 [-0.0616, +0.0138] | -0.0007 [-0.0312, +0.0290] | **-0.1573 [-0.2011, -0.1123]** |
| outline (acc.) | 0.7206 | 0.7500 | +0.0441 [-0.0098, +0.1029] | +0.0245 [-0.0343, +0.0833] | -0.0196 [-0.0686, +0.0343] | +0.0245 [-0.0344, +0.0931] |
| viewpoint (acc.) | 0.6388 | 0.6388 | -0.0038 [-0.0570, +0.0418] | +0.0000 [-0.0495, +0.0456] | +0.0038 [-0.0380, +0.0457] | **-0.0684 [-0.1293, -0.0114]** |
| dither (acc.) | 0.8261 | 0.8434 | **+0.0308 [+0.0061, +0.0568]** | +0.0271 [-0.0000, +0.0518] | -0.0037 [-0.0247, +0.0148] | **-0.0395 [-0.0715, -0.0062]** |
| edges (acc.) | 0.6864 | 0.6692 | -0.0038 [-0.0306, +0.0268] | +0.0038 [-0.0249, +0.0344] | +0.0076 [-0.0172, +0.0344] | -0.0363 [-0.0765, +0.0058] |

Edges inside `reddit:PixelArt` (235, majority 0.570): base 0.574, lgbm 0.528,
frozen 0.562, lora 0.579, head 0.579 - all within 2.6 cards of the majority.

Read with the bounds:

* **The LoRA buys nothing over the frozen tower on any task**: every
  `lora - frozen` interval straddles zero, within +-0.003 AUC on reject and pixel
  art (a twentieth of § 4g's held-out-source cost), +-0.02 to +-0.05 on the SEEN
  four. A fine-tuned tower also means re-embedding the corpus per retrain,
  where both round loops refit a head in ~24s. It is not adopted.
* **The tower's own heads lose everywhere it can be seen**, as § 14cv's did:
  a 21M net fine-tuned on 17k cards is not a booster over 1,300 stored features.
* **The frozen vector's two intervals clear of zero are small or not the
  bar.** Pixel art +0.0009 AUC is the size § 14df already offered from a wider
  LightGBM (+0.0007). Dither +0.031 is against the logistic probe, not what
  ships: on entry 51's rows the shipped `stats.dither` cut scored 0.8446 and
  was matched by a learned head within +-0.03 (§ 14df), and this run's 0.857
  is on different rows with no rule arm, so the gain over the cut is unread.
* **On the SEEN four the probe is blind, not negative**: +-0.03 to +-0.05 is as
  wide as every difference on those attributes, at 204-811 labels.

**Throughput**: the frozen embed is 477 img/s over 19,640 files (decode on
`util.tmap`), i.e. ~24 min corpus-wide; one LoRA epoch 101 img/s at 99% of the
card and 154W, the nested run ~118 img/s at 100%/176W, 2.1h for 30 towers.
Scoring is CPU (LightGBM on all cores, the card at 2-3%), 5.4 min.

Nothing wired. Not tried: `dinov3-convnext-tiny` (the entry's fallback if
ViT-S lost - it did not lose so much as tie, and a second backbone at the same
bounds would need a reason to expect more), and more LoRA seeds.
