# § 14eo. A pixel-correct SigLIP input is not better, and the stored one stays (2026-09-23)

The question was whether `emb_image`'s input path damages pixel art, and
whether a faster uint8 path could replace it. The stored path is
`caption.prepare`, which nearest-upscales by one integer until the *long* side
reaches 384. `SiglipImageProcessor` then squashes the result to 384x384 with
BILINEAR and flattens RGBA with `convert("RGB")`. On 2,000 live `clean_path`
files, 30.5% carry transparency. 5.5% have RGB under alpha=0 that is not a
single colour, and the model sees that noise. 10.4% are semi-transparent,
which `convert` shows at full strength. 49% are under 384 on a side with a
non-integer or non-square factor, so the processor *upsamples* at least one
of their axes bilinearly.

The candidates were:

* `box`: nearest-upscale each axis by an integer to at least 384, then BOX
  (area) down to 384x384. This is "sharp bilinear", the textbook treatment for
  pixel art.
* `box_k`: `box` with alpha composited onto black.
* `old_k`: the stored path with only that composite added.

All inputs are uint8 and normalised on the card as x/127.5-1. The script is
`probes/embed_prep.py` (`more` for the second pass); the differences are
paired over items with a 95% bootstrap.

| vs stored path | variants top-1 (n=2,000 proved families) | zero-shot subject top-1 (n=375, 319 hand-written subjects) |
|---|---|---|
| `box` | **-0.0100** [-0.0200, -0.0005] | -0.0107 [-0.0267, +0.0053] |
| `box_k` | -0.0020 [-0.0130, +0.0090] | -0.0133 [-0.0320, +0.0027] |
| `old_k` | +0.0050 [-0.0030, +0.0130] | -0.0027 [-0.0080, +0.0000] |

**`box` is worse on families**, and its CI excludes zero. It is also below the
stored path on subjects. SigLIP was trained on bilinear-resized web images:
the ramps are in its distribution, and crisp 1-pixel steps at a 14-pixel patch
size are not. The textbook answer for a person's eyes is the wrong one for
this encoder.

**Compositing the alpha is neutral.** `old_k` is inside ±0.013 on both
yardsticks, and it changes only the 5.5% of files with junk under alpha. It is
not worth moving vectors for.

**Nor is it a drop-in replacement.** Against 815 stored vectors, `box` reads a
mean cos of 0.9822 with p1 0.9005, while the stored path recomputed reads
1.0000 with p1 0.9995 (the fp16 noise floor). Adopting it would therefore
mean a re-embed, which would buy nothing.

**The CPU saving is not there either.** Single-thread, the stored path is
2.2 ms/image and `box` is 1.2 ms/image on the variants sample. At the stage's
53 img/s (card 100%, 180-196 W) that is 0.05 of a core, so the uint8 handoff
is not worth a second preprocessing path.

**Not adopted; `caption.prepare` and the processor stay as they are.** The
integer nearest pre-upscale is kept: it is what stops a 16px sprite being
bilinear-upsampled 24x. What this section settles is the *last* resize, the
one from roughly 384 to exactly 384. The model's own processor owns it, and a
pixel-art-correct replacement measured no better.
