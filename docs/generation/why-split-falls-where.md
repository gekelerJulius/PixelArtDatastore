# Why the split falls where it does


**Pixel space wins on exactness and loses on semantics.** A pixel-space
diffusion transformer (PixelDiT, NVIDIA, CVPR 2026) drops the autoencoder
entirely and generates in RGB. That means a 1 px hard edge and a 12-colour
palette are exactly representable, and alpha is one more channel rather than the
whole latent-transparency apparatus that LayerDiffuse needs. It also means the
model knows only what our corpus teaches it. 1.35M pixel-art images will never
teach it what a watermill, a phylactery or an isometric tavern is. PixelDiT's
own text-to-image model is 1.3B parameters trained on a general web corpus; we
cannot reproduce that on one 4070.

So: pixel space for the job where semantics are shallow and exactness is
everything (one sprite, ≤128 px), pretrained latent model for the job where
semantics are everything (a scene).

**The VAE problem is a problem we have already solved once.** The standard
failure of latent models on pixel art is well documented — output is
*pixel-styled*, grid alignment breaks, a 16-colour sprite comes back with 200+
colours and gradients. We do not fight it. We generate at scale and snap back:

1. Train on `clean_path` upscaled **nearest-neighbour by an integer**. A 64×64
   sprite at 8× is 512×512 of hard 8 px blocks, one per latent cell, which a
   VAE reconstructs as drawn when the palette's shades are 16+ levels apart.
   It merges finer ramps, because colours drift 2-4 levels. Below 6× `clean`
   often misses the grid (`docs/measured/pixels-and-sheets.md § 14jn`).
2. Condition on `native_w`/`native_h`, `pixel_scale`, `n_colors`.
3. Generate at 512, then run **`pad/clean.py` on the output**.

`clean` was written to undo JPEG damage: find the grid, per-block median, merge
the colour cloud back to a palette. VAE damage is the same shape of problem and
the same code applies. It is already benchmarked against sprites whose true
palette is known. This is the single biggest reason this project starts ahead of
where anyone else would.

**Base model choice.** FLUX.2 [klein] 4B base, because it is Apache 2.0,
undistilled specifically for finetuning, fits ~13 GB in bf16 (FP8/NVFP4
checkpoints exist), and BFL's own training guide gives 12 GB as the LoRA
requirement for the 4B. Decisively, it does **multi-reference conditioning
natively**, inside the model, with no IP-Adapter — which is two of our three
must-haves for free.

Rejected, with reasons worth not relitigating:

* **SDXL** — deepest LoRA and ControlNet ecosystem, but weakest prompt
  adherence of the candidates and no native multi-reference.
* **SD 3.5 Medium** — fits 12 GB, no reference conditioning story.
* **Z-Image (Tongyi, 6B, Apache 2.0)** — a strong, efficient S3-DiT and a real
  candidate on licence and size, but the editing/reference variant's
  availability was unclear at the time of writing. Recheck before committing; if
  `Z-Image-Edit` has shipped with multi-reference, it is worth benching against
  klein.
* **klein 9B** — better, non-commercial licence, will not train on 12 GB.
