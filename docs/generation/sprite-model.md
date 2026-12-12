# Sprite model


**It has to beat klein on sprites, or it is not built.** From scratch is
acceptable only if it measurably wins ([requirements](requirements.md)), and
the thing it has to win against is the scene model's own route applied to a
sprite: klein with a LoRA on integer-upscaled sprites, snapped through
`clean`, background keyed out for alpha. Its VAE keeps the drawing on
palettes 16+ levels apart and merges close-shade ramps (§ 14jn), so that
is where this model can win. TODO 156 trains the sprite arm; TODO 157's bar is to beat both on `pad bench gen`'s on-grid
rate,
palette and prompt cosine.

### Architecture

A pixel-space diffusion transformer, no VAE, ~200–400M parameters - sized to
train on one 4070 in weeks, not months. Two shapes are open and the
kill-gate of TODO 157 runs both before either is booked:

* **PixelDiT** (arXiv 2511.20645): patch-level blocks for global structure,
  pixel-level blocks for exactness. The design this section was written on.
* **A plain transformer with U-shaped skips** (PixelU, arXiv 2606.27760),
  which finds a complex pixel decoder buys nothing once the model predicts
  the clean image. Simpler, so it is the default unless PixelDiT wins.

Three choices hold for both, and each is a photo default that is wrong here:

* **x-prediction.** The network outputs the clean image (JiT, PixelU), not
  the noise or the velocity, and the flow-matching loss is taken on it. A
  sprite is flat regions of a dozen colours: the clean target sits on that
  palette manifold, while a noise target is full-rank in every pixel. It
  also puts a clean estimate in hand for an auxiliary loss (hard edges, a
  palette term), which is a bench arm and not a default.
* **The timestep shift is re-fit, not copied.** SD3's shift is set for
  512-1024 px photographs; a 64 px, 12-colour sprite loses its palette at
  far less noise. A short sweep at the first stage picks it.
* **The RGB under alpha 0 is not a target.** It is undefined and 5.5% of live
  files carry junk there (`exact=True` keeps it for the hashes), so the loss
  masks the colour channels where alpha is 0 or the model learns the junk.

* **Channels: 4.** RGBA. Alpha is one more channel rather than the
  transparency machinery a latent model needs; it is not 1-bit (a quarter of
  transparent files carry drawn glows and shadows), and [alpha](alpha.md)
  says which files are thresholded at export.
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

**Why not diffuse in DINO's own space (RAE).** Representation Autoencoders
([arXiv 2510.11690](https://arxiv.org/abs/2510.11690)) go one step further than
REPA. They make a frozen DINOv2 or SigLIP encoder the latent space and train only
a decoder from it. "What things are" is then the space itself, and convergence
beats a VAE's. That is the wrong trade for this model. The follow-ups name the
cost as exact reconstruction, with off-manifold samples decoding to artifacts
([2512.17909](https://arxiv.org/abs/2512.17909)), and recon fine-tuning of the
encoder to recover it ([2609.28473](https://www.alphaxiv.org/abs/2609.28473)). A
sprite is pixel-exact at its native grid, and DINO only sees it at 224 behind 14
or 16 px patches, so one token covers a 16x16 sprite's whole width. The decoder
would have to invent the grid and the palette that pixel space keeps by
construction. REPA's pixel-space variants (PixelREPA, PixelDiT2) keep both
halves: the encoder's knowledge as a loss, the pixels as the output. RAE is a
kill-gate arm only if its decoder reconstructs held-out sprites pixel-exact
after `clean`.

### Curriculum: a quality anneal, no phase 1

Broad first, narrow at the end, and pixel art from the first step. An
earlier design opened with 40% of steps on smooth digital painting, so that
silhouette and anatomy came from non-pixel art before the anneal narrowed to
the grid, with a 5-10% replay of it in phase 3 to stop the semantics
decaying. **It was dropped on 2026-10-19 (owner, TODO done/154)**, for four
reasons:

* It answered a shortage that is gone. It was written against ~1.35M images;
  the gated pool is 5.86M, 2.49M of them sprite-sized and 3.29M over 128 px
  (TODO 153's counts).
* Its data was never digital painting. It is the medium gate's ~1.80M
  retirements - photos, 3D, voxels, screenshots, low effort - and `pad-purge`
  deletes their files (2 of 9,003 on disk), which it goes on doing.
* The semantic breadth arrives cheaper: a pretrained text encoder, REG and
  REPA against encoders that already know what a watermill is (PixelDiT2,
  arXiv 2609.24919, grounds a pixel denoiser on a frozen encoder the same
  way), and grid-aligned native crops of the 3.29M scenes, which are pixel
  art and on disk.
* If an eval shows vocabulary gaps, the filler is the scene model's own
  output: klein sprites snapped through `clean`, made on our card for the
  concepts that are missing, not someone else's paintings.

The knob is quality inside pixel art, the scene model's ramp:

| Phase | ~Steps | Data |
|---|---|---|
| 1 | 70% | `sprite-pretrain`: every gated row that fits a stage, plus grid-aligned native crops of scenes |
| 2 | 30% | `gen_set_sprite_anneal` (TODO 153: a `pix_conf` cut tighter than the gate's, 50's `reject_p` cut, 86's taste cut), low LR, 10% replay of phase 1 so its breadth does not decay |

The split is a starting guess for the per-phase checkpoints to correct.
There is no style tag: without non-pixel data the medium is a constant.

Two process rules:

* **Do not run the resolution curriculum and the style anneal at once.**
  Resolution stages first, then the quality anneal inside the final stage, or a
  quality change cannot be attributed to either.
* **Checkpoint at every phase boundary** as well as on the 30-minute clock. The end of the anneal is not
  automatically the best model; grid integrity and `medium.notpix_of` on outputs will show
  where it peaked.
