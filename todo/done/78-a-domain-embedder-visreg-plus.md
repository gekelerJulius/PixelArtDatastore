## 78. A domain embedder: VISReg plus a SigLIP2 map

* **Status quo** — one embedder, SigLIP2 so400m, one vector per image in
  `emb_image`, 5,032,125 live on 2026-09-25 after the medium and v4 gates.
  It is coarse-grained strong and fine-grained weak, and the gap
  is the whole case for this entry: right-vs-wrong caption AUC **0.978**,
  single-tag AUC **0.68-0.76** (`pad/finetune.py`'s docstring), suspects head
  **0.958**, and near-duplicate family retrieval **0.982 cat@1 / 0.989 mAP**
  on `--set variants` (500 images, 176 proved families, CPU, 38.8 img/min) -
  drawn from the pre-dedupe grouping, so it is a regression guard and needs a
  re-measure before it is quoted as a baseline (§ 14ef).
  Two supervised LoRA attempts on top of it have both lost: the family-positive
  fine-tune scored 0.429 [0.188, 0.679] on frame-vs-different against the base
  model's 0.536 - it learned "same drawing, different palette" -
  (docs/measured/duplicates.md § 14bl), and the suspects LoRA was -0.012 AUC
  [-0.027, +0.002] and killed at fold 0 of 5 (docs/measured/pixels-and-sheets.md
  § 14cv). Both had a label to memorise. Self-supervision over 5M live
  images does not.
* **Improvement** — train an embedder from scratch on the corpus with
  **VISReg + a map**, and beat SigLIP2 on the fine-grained probes it is weak
  at. VISReg (arXiv 2606.02572) is the current head of the VICReg -> SIGReg /
  LeJEPA (2511.08544) line: it keeps VICReg's per-dimension variance term for
  scale and replaces the covariance term with a Sliced-Wasserstein *sketch*
  against an isotropic Gaussian, so the embedding distribution itself is the
  thing regularised and euclidean distance is meaningful without a cosine.
  Its four terms, as published:

      L_pred   = (1/V) sum_i || mu_g - z_i ||^2         invariance
      L_scale  = (1/D) sum_j (1 - sigma_j(Z))^2         variance
      L_shape  = (1/K) sum_k || sort(Z~ w_k) - q_N ||^2 sketch, Z~ = Z/(sg(sigma)+eps)
      L_center = || mu ||^2

  with lambda 0.9 on a large set, component weights 1/1/1, K = 4096 slices
  (robust down to D/8), projection dim 256, effective batch 512, AdamW wd 5e-2,
  bf16, cosine schedule.

  **The map is not optional and not an ablation.** The owner has run plain
  VISReg and VISReg-with-an-anchor and the anchored version strictly wins; the
  literature agrees, in two shapes we can copy - a *static* map (S-JEPA /
  GMM-anchored JEPA, 2606.19398 and 2602.09040: fit a mixture once on frozen
  features, predict its **soft posteriors** by KL at masked positions, decaying
  weight, and the softness is the point because a hard cluster id collapses the
  boundary cases) and a *learned* map (Anatomy-Anchored Self-Supervision,
  2605.25402: distil a frozen foundation model through a small head). PDFs of
  all of these plus VICReg, LeJEPA, Weak-SIGReg (2603.05924), Gaussian Joint
  Embeddings (2603.26799), SiamJEPA (2607.04044) and hidden-layer
  self-distillation (2603.15553) are in `papers/`.

  **Plan the learned map first**, because its target already exists: 5M+
  frozen SigLIP2 vectors are in `emb_image` and need no forward pass. A linear
  head g: R^256 -> R^1152 on top of the student, cosine loss against the stored
  vector for the same image, weight decaying to a floor rather than to zero
  (the anchor is a stabiliser for the whole run, not a warm-up). The static
  GMM map is the fallback and costs one k-means over the same vectors.

* **Spec, pinned by the owner 2026-09-25.**
  * **Model** - ViT-S/8 from scratch, 4 input channels (RGBA, alpha is not a
    colour), straight (not premultiplied), with RGB zeroed wherever alpha is
    0 - 5.5% of live files carry junk there, and the model would read it.
    The stored vector is **1920-d**: the last 4 CLS tokens plus the
    patch-token mean, stored as `halfvec`, under pgvector's 4000-d index cap.
    The loss sees a 256-d projector on the last CLS only, as the paper does.
  * **Views** - 2 global = the *whole* image NEAREST-fit to 128 (the only view
    the map is applied to, since the stored SigLIP2 vector is of the whole
    image, entry 94); 6 local = 64px crops at the native grid. Native max side
    is p50 160 / p75 413 on a 102k sample, so a native-only crop would never
    show half the corpus whole.
  * **Loss** - VISReg reimplemented from Algorithm 1. The code (CC BY-NC 4.0)
    was pulled on 2026-09-12 for an unanswered "moved to altos-labs" and the
    HF weights 401; LeJEPA's is CC BY-NC 3.0, so neither is copied. Shape
    quantiles are **per view** (the forks sort each view's batch), so the per-view
    batch B is what issue #6's bs16 failures were about: B >= 256. λ starts at
    0.6 - the small-data value, and where 0.8/0.9 failed on one GPU.
  * **Map** - linear 1920 -> 1152, cosine against `emb_image` on the global
    views, weight 1.0 -> 0.1 floor (SALT, 2509.24317: a student of a frozen
    teacher beats it, and its quality barely tracks the teacher's).
  * **Augmentations**, pinned 2026-09-25. The rule under all of them: every
    output pixel is a pixel of the input, a colour of its palette mapped
    one-to-one, or alpha 0. Colour ops act on the palette, never on pixels, in
    OKLab (L in [0, 1]), over alpha > 0 pixels only.
    * **G1, the map view - no augmentation.** The canonical `features.fit` to
      128: it is what the stored SigLIP2 vector is compared against.
    * **Canvas re-margin** (alpha images, p 0.5, every other view): trim to
      the alpha bbox, re-pad 0-25% of the side per edge, independently, alpha 0.
      Upload margins are arbitrary, so this is a nuisance the model should drop.
    * **G2 placement**: max side <= 64 -> integer scale k in {kmax-1, kmax}
      (k >= 1) at a random integer offset; larger -> NEAREST shrink with a
      random sampling phase in [0, step), so each epoch drops different rows.
    * **Locals, 6 x 64px**: window side s in {16, 32, 64} native px, NEAREST
      x{4, 2, 1}, uniform over the sizes the image can fill; overhang pads
      alpha 0. On sheets, half the locals are one whole `groups.cells` cell
      instead. **A window under 10% opaque is redrawn** (4 tries, then the
      most opaque): empty views are identical across images and would teach a
      false invariance.
    * **Palette, per view, p 0.8.** One of:
      * nudge a fraction f in [0.1, 0.3] of the colours (at least 1): dL in
        +-0.04, chroma x[0.85, 1.15], hue fixed;
      * or a global map: contrast x[0.85, 1.15] about the mean L, brightness
        +-0.03, saturation x[0.85, 1.15].
      Rejected and redrawn if the L-order of the colours flips (the shading
      ramps) or two colours collide after rounding to uint8.
    * **Palette merge** (p 0.15, >= 8 colours): the 1-2 closest pairs under
      dE 0.03 fold into the more frequent one. That is a smaller palette of
      the same drawing, which is how artists revise.
    * **Flatten** (alpha images, p 0.1, not G1): composite onto black, white
      or the image's darkest or lightest colour, and the view goes out with
      alpha 255 everywhere. It is a palette op like the rest: each RGBA entry
      is blended over the background once, so a semi-transparent glow becomes
      the one colour a browser would show, and alpha-0 entries become the
      background, never their junk RGB. **Key** (opaque images whose
      four corners share one exact colour, p 0.1): that colour's
      border-connected region -> alpha 0, only if it is 10-90% of the area.
      Both happen to real copies between sites.
    * **Sheets** (p 0.3): drop 10-30% of the cells to alpha 0, keeping >= 2;
      with p 0.2, permute the cells when all of them are the same size.
    * **Cutout**: p 0.5 on locals, 0.3 on G2. 1-3 rectangles aligned to the
      view's k, <= 30% of the opaque area, alpha 0 and RGB 0. **Token drop**
      0.25 on locals only, and it is a throughput knob as much as an
      augmentation: calibrate it against the rate.
    * **Out** - hflip (facing is an `attrs` facet), rot90 and vflip
      (viewpoint), hue rotation (the colour half of `attrs` and a recolour
      family's whole difference), blur, noise, JPEG, dither, grayscale, alpha
      fade and small-angle rotation (they invent colours or uneven pixels).
      Also out: CutMix and mosaic (they fabricate sheets), and
      family/frame/author positives, which leak the yardsticks, and which
      § 14bl lost the same way. A cyclic roll of a seamless tile is safe and
      waits for entry 57 to mark the tiles.
  * **Data** - all live, minus 10% of the pixilart authors with >= 5 images,
    who are held out for the artist-retrieval yardstick.
  * **Consumers**, each scored on its own yardstick, and any improvement over
    today counts: a second vector for the heads (`probes/multitask.py --extra`,
    a task's CI excluding zero with no other task regressing); a replacement
    for image-only neighbours, dupe suspicion and `/pairs` (held-out-author
    artist retrieval, the § 14ba family margin, animation-frame retrieval); and
    a REPA encoder (8px patch tokens, a candidate in build step 5's REPA
    bench, which § 14fi priced). Image-only (§ 14bb), so `align`, `notpix` and search stay on
    SigLIP2.

* **Yardstick.** The +0.011 AUC bar is replaced: reject and pixel art sit at
  0.986/0.990 (CI ±0.0015) and the four SEEN tasks are ±0.03-0.05 wide, so
  it cannot resolve. The label-free retrieval tasks above can - 126,611
  pixilart authors have >= 5 live images. Family retrieval on
  `--set variants` stays a **regression guard**: anything under ~0.98 means
  broken. Benchmark under a new name; `emb_image` is SigLIP2's table.
  **Not gated by the cheaper-looking version** - a VISReg term at 1-5% of
  `finetune.py`'s LoRA loss. The supervised half of that loss is what lost
  twice (§ 14bl, § 14cv).
* **Code ready** — yes, not yet run on the card. `pad/viscache.py` (cache +
  views), `pad/visreg.py` (model, loss, loop, embed), `pad visreg
  build|train|embed`, `probes/visreg_eval.py` (the three retrieval yardsticks
  against SigLIP2 with a label-bootstrap CI), `tests/test_visreg.py`. The
  cache is native pixels, palette-indexed and zstd'd per image: a uint8 plane
  (uint16 past 256 colours, 17% of rows), a side capped at 1024 NEAREST (6%).
  On 3,000 rows (`probes/visreg_size.py`): **17.5 kB/img, 88 GB corpus**
  (x9.4 over raw, 5.0 TB uncapped and unpacked), built at 617 img/s = 2.2h on
  cores 8-19; one loader worker spends 0.09 ms on read + zstd and 2.6 ms on all
  eight views, **~4,600 img/s on 12 workers** - 10x the model, so the card
  is the limit. The projector reads the last *two* CLS (appendix A.1), not the
  last one. Sheet cells come from the raw lattice on `sheet > 0` rows: today's
  detector finds no grid at all in 161 of 200 of them, so those flags are
  stale (entry 87's territory). No table records animation frames (`groups`
  has no `animation` row, `pair_verdicts` no `frame` one), so the frames
  yardstick decodes 4 distinct frames from each of 1,000 held-out GIFs and
  keeps their SigLIP2 vectors beside them. `--map 0` is the ablation's
  plain-VISReg arm. The real build ran at ~100 img/s beside the pipeline's
  `clean` backlog (same cores), not the 617 measured alone: start it after
  `clean` is caught up. **Calibrated 2026-09-25** on a 250k-row partial
  cache: **209 img/s** (x8 views) at batch 256, card 99-100% / 197-199 W of a
  200 W cap, 5.9 GiB, 7 loader workers on cores 0-7 keeping up. Every block
  under activation checkpointing; 9, 6 and 0 of 12 all OOM (a global-view
  block's activations are over a GiB), so the recompute's ~25% is the price
  of batch 256. 24h is 18.1M images, 70,600 steps, ~3.8 epochs of the train
  split; each 1h ablation arm is `--steps 2900` (`--map 0` for the plain one).
  `torch.compile(dynamic=False)`: dynamic shapes made the token-drop count a
  symbol the checkpoint could not lift.
* **Time** — a day of human work. Card, **~24h, owner-approved**: a 10-minute
  rate and memory calibration beside `nvidia-smi`, a 1h ablation with and
  without the map, then the main run checkpointed every 4h, each checkpoint
  scored on every yardstick so the result is a curve and not one point.

**1h ablation (2026-09-25, 2,900 steps, 227 img/s, card 100%/198W/7.4 GiB).**
mAP@10 vs SigLIP2 (.246 authors / .861 variants / .888 frames), 95% label
bootstrap. The map arm scored 0.171 / 0.442 / 0.838 alone, and stacking it
added +.009 [+.002, +.015] on authors. The no-map arm scored lower alone,
0.148 / 0.355 / 0.826. Stacking it added +.013 [+.009, +.017] on authors and
+.010 [+.006, +.016] on frames. The map wins on every set on its own, so the
main run keeps it. The variants gap is recolours alone: copies score .995,
recolours .339 against .798 for SigLIP2. That follows from the hue-fixed
nudge, and it costs nothing, because `variants.py` proves recolours by
`shape_sha` and needs no embedding (`probes/visreg_vardiag.py`). Main run started
22:01, 70,600 steps at 210 img/s, 100%/198W.

**2026-10-04 - closed.** The main run finished 2026-09-26
(`visreg/runs/main/step-0070600.pt`, 70,600 steps) and was scored on every
consumer this entry named. Heads: +.0018 [+.0006, +.0030] pixel AUC and nothing
else, so they stay on SigLIP2 (§ 14ey). Retrieval: stacked +.037 [+.033, +.041]
mAP@10 on held-out authors, +.012 on frames and -.092 on variants (recolours
only). Storing it is entry 98, which waits on 103's triplets. The REPA candidate
belongs to build step 5's bench (§ 14fi). Nothing is left that belongs to this
entry.
