# Sprite model


### Architecture

A pixel-space DiT in the PixelDiT family: patch-level blocks for global
structure, pixel-level blocks for exactness, no VAE. Target ~200–400M
parameters — sized to train on one 4070 in weeks, not months.

* **Channels: 4.** RGBA. Alpha in pixel art is binary, not a matte, so this is
  an easy channel to learn and it removes the need for any transparency
  machinery.
* **Resolution stages: 32 → 64 → 128.** Native, not upscaled. A 64×64 sprite is
  12,288 values; the whole point of this model is that the data is tiny.
* **Conditioning: tags, not free text.** See
  [Conditioning text](#conditioning-text). The sprite model gets the tag prefix
  and a short subject phrase, not paragraphs. The text encoder is still
  unchosen: cross-attention needs per-token features (a T5 or a Qwen3
  encoder, run at train time), so the pooled Qwen3 vectors the store already
  holds do not serve it.

### REPA supervision, from vectors we already have

Representation alignment (REPA) regularises a DiT's hidden states toward a
pretrained encoder's features and cuts training iterations by >17.5×; the REG
variant reports an L-size model at 400K iterations beating an XL+REPA model
trained 10× longer. This is the difference between "trainable on a 4070" and
"not".

The alignment target is normally computed on the fly with a frozen DINOv2. We do
not need to: **`emb_image` already holds a SigLIP2 vector for every image in the
corpus**, 1.35M of them, computed once. Feed those as the REPA target. If bench
says DINOv3 aligns better, `pad bench embed` is the existing mechanism for
deciding that, and a second stored column is cheap.

This is the strongest structural advantage the store gives the sprite model, and
it should be in from the first training run, not added later.

### Curriculum: the `notpix` anneal

Broad first, narrow at the end. Non-pixel digital art teaches silhouette,
anatomy, composition and colour relationships — knowledge that transfers to a
64×64 knight. Pixel art teaches grid, palette and dithering, which is a much
narrower thing and does not need a million images.

The knob is **not** a binary pixel-art flag. It is `stats.notpix`, which is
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
