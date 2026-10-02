# Sprite model


### Architecture

A pixel-space DiT in the PixelDiT family: patch-level blocks for global
structure, pixel-level blocks for exactness, no VAE. Target ~200–400M
parameters — sized to train on one 4070 in weeks, not months.

* **Channels: 4.** RGBA. Alpha in pixel art is binary, not a matte, so this is
  an easy channel to learn and it removes the need for any transparency
  machinery.
* **Resolution stages: 32 → 64 → 128, each a pixel budget, bucketed.** Native,
  not upscaled. A 64×64 sprite is 12,288 values; the whole point of this model
  is that the data is tiny. A stage is s² pixels rather than an s×s square. Its
  buckets are w×h on an s/8 grid, with w·h ≤ s² and aspect at most 4:1. A
  sprite goes to the smallest stage with a bucket that holds it, into the
  holding bucket nearest its aspect. It is padded with alpha 0 and conditioned
  on its native w×h. A bucket under 1% of its stage is removed, and its
  sprites are padded into the next one. Measured on the live store
  (`docs/measured/pixels-and-sheets.md § 14fh`, `probes/aspect_buckets.py`),
  the train tier's stages are:

  | Stage | Rows | Buckets that clear 1% |
  |---|---|---|
  | 32 | 810 | 32×32 91%, 20×48, 28×36, 24×40 |
  | 64 | 21,861 | 64×64 76%, 56×72, 72×56, 40×96, 48×80 |
  | 128 | 183,769 | 128×128 61%, 112×144, 96×160, 80×192, 144×112, 160×96 |

  Against square stages this admits **+7.6%** of the train tier (14,706 wide
  sprites up to 208×64 that fail `≤ 128` on one side). It moves canvas fill
  only from 0.680 to 0.702 at 128. The padding is size, not shape: a 70px
  sprite in a 128 budget is mostly empty whatever the bucket. The bucket
  list is re-measured when `sprite-pretrain` is materialised, because the
  population under it moves with every gate.
* **Conditioning: tags, not free text.** See
  [Conditioning text](#conditioning-text). The sprite model gets the tag prefix
  and a short subject phrase, not paragraphs. The text encoder is still
  unchosen: cross-attention needs per-token features (a T5 or a Qwen3
  encoder, run at train time), so the pooled Qwen3 vectors the store already
  holds do not serve it.

### REPA supervision: a small encoder on the fly, and REG from the store

Representation alignment (REPA) regularises a DiT's hidden states toward a
pretrained encoder's features and cuts training iterations by >17.5×; the REG
variant reports an L-size model at 400K iterations beating an XL+REPA model
trained 10× longer. This is the difference between "trainable on a 4070" and
"not".

REPA's target is **per patch**: each DiT token is aligned to the encoder's
feature for the same patch. `emb_image` is one pooled SigLIP2 vector an image,
so it cannot be that target. It serves REG's global token, which is the half
of the store's advantage that survives, at no cost. An earlier version of this
section called the stored vectors the REPA target, and that was wrong.

The per-patch target is computed on the fly, from the sprite's integer-NEAREST
upscale. It is cheap everywhere except at SigLIP2's own 384
(`docs/measured/throughput.md § 14fi`, against a ~300M stand-in DiT at 68 img/s):

| Target | Share of a train step |
|---|---|
| DINOv2-S or DINOv3-S, 16×16 | ≤3.3% |
| DINOv2-B (REPA's default), NaFlex at 64 patches | ~7.5% |
| NaFlex at 256 patches | 24% |
| SigLIP2 at 384, the stored model | 52% |

Caching a coarse token grid is dominated. 4×4 SigLIP2 tokens are 52 GB for
`sprite-pretrain` plus a 6.3h pass, which buys back ≤3% of a step. A cache also
freezes the target to one augmentation, so a flipped sample would align to the
unflipped image. Which target *aligns* best is build step 5's bench: none, REG
only, DINOv2-S, DINOv3-S, DINOv2-B and NaFlex-64, at a fixed step count, on
FD-DINOv2 *and* FD on SigLIP2, because a DINOv2 target is partly scored by
itself on the first. It should be in from the first training run, not added
later.

### Curriculum: the `notpix` anneal

Broad first, narrow at the end. Non-pixel digital art teaches silhouette,
anatomy, composition and colour relationships — knowledge that transfers to a
64×64 knight. Pixel art teaches grid, palette and dithering, which is a much
narrower thing and does not need a million images.

The knob is **not** a binary pixel-art flag. It is `image_stats.notpix`, which is
already a continuous ranking of how unlike pixel art an image looks.

| Phase | ~Steps | Data |
|---|---|---|
| 1 | 40% | no cutoff — everything, including smooth digital painting |
| 2 | 40% | sample-weighted by `notpix`, weight sliding toward the low end |
| 3 | 20% | hard cutoff at the review-established threshold, low LR, **5–10% replay of phase-1 data** |

The replay in phase 3 is load-bearing: without it the semantic knowledge from
phase 1 decays while the style locks in, and the model forgets what a watermill
is at exactly the moment it learns to draw pixels.

**Tag the style in phases 1 and 2.** Put `pixel art` / `digital painting` /
`photo` in the conditioning prefix from the start. Then the model never unlearns
anything — it learns the styles as distinct conditions and the anneal sharpens
the pixel-art mode rather than fighting the others. This also yields a CFG
handle at inference, and incidentally produces the style-contrast set that
[sources.md](../sources.md) wanted Lexica for.

Two process rules:

* **Do not run the resolution curriculum and the style anneal at once.**
  Resolution stages first, then anneal style inside the final stage, or a
  quality change cannot be attributed to either.
* **Checkpoint at every phase boundary.** The end of the anneal is not
  automatically the best model; grid integrity and `notpix`-on-outputs will show
  where it peaked.
