# § 14ik. Qwen-Image-Layered is not a cut, a teacher or an augmenter on pixel art (2026-10-13)

Entry 128's kill-gate, stopped by the owner's call at 8 of the 50 images
(4 cards5 gets wrong, 4 it gets right, alternating; `probes/layered.py`,
seed 128, cards with an OCR text box left out).

**The stack that fits the 4070.** diffusers 0.41 `QwenImageLayeredPipeline`;
the transformer from `unsloth/Qwen-Image-Layered-GGUF` at Q3_K_M (9.9 GB), the
text encoder `OzzyGT/qwen-image-layered-bnb-4bit-text-encoder`, model CPU
offload, the card's settings (640 bucket, 4 layers, 50 steps, true CFG 4.0).
The input is the native image on grey 128, enlarged by an integer NEAREST
factor and centred on a canvas that is exactly the pipeline's own bucket, so
the pipeline's resize is the identity and one native pixel is a k x k cell.
diffusers 0.41 dequantises GGUF weights inside its `Linear` only, so this
model's one `nn.Embedding` (stored BF16) arrives as raw bytes and the first
step dies; the probe rebuilds it from the file.

**Rate.** 528 s/img median (515-565, n = 8) at 10.4-10.6 s a step, the card
at 98-99% and 196 W of 200, peak 11.8 GB. It is saturated, so this is the
model and not a misconfiguration. 2.6M images are 43 years; a few thousand
are weeks. The entry's bar for a corpus pass was one minute.

**(a) As a cut.** A layer's alpha > 0.5, majority-voted per native cell, is
one instance; `objects.match` against the graded pieces.

| reading | wrong half | right half |
|---|---|---|
| bottom layer is the backdrop | 0/4 [0.000, 0.602] | 0/4 [0.000, 0.602] |
| oracle: any set of layers dropped | 1/4 [0.006, 0.806] | 1/4 [0.006, 0.806] |
| oracle + connected pieces | 1/4 [0.006, 0.806] | 2/4 [0.068, 0.932] |

The bar was 20 of 25 on the wrong half, 0.80. The only reading a teacher
pass could run is the first, and its upper bound of 0.602 is three quarters
of the bar. The oracle rows pick the layers to drop by looking at the
answer; they are there to show that the miss is not a layer-order
convention, and even they leave the wrong half needing 19 of the remaining
21. Pooled over both halves the usable reading is 0/8 [0.000, 0.369]: the
model does not even reproduce the cards cards5 already gets right. What it
does instead is layer by depth of *scene* - margin, panel, lettering, figure
(465856) - and it glues a panel's frame line to the figure in front of it
(subject IoU 0.78 against `match`'s 0.8), or returns two whole-canvas layers
and one outline (4078968).

**(c) As pixels.** Share of a layer's opaque pixels more than ΔE 5 (CIE76)
from the nearest source-palette colour: median 0.331, p10 0.021, and 1 of 8
images inside the 2% bar [0.003, 0.527]. The median is 16x the bar. Alpha on
the native grid is the half that holds: a median 1.0% of a layer's cells are
half-covered over the 6 images that ran on the grid (one at 31.8%). So the
layers keep the grid and repaint the colours, which is the diffusion-output
risk `docs/model-research/object-hierarchy.md` named.

**(b) Occlusion fill was not dealt.** Its only consumer is the augmentation
in (c), which fails on palette whatever the fill looks like, and 8 images do
not hold 20 overlap cases. No owner cards were spent.

**What this does not say.** n = 8 bounds the usable cut below 0.60 on the
wrong half and says nothing finer; one quantisation (Q3_K_M) and one
resolution were run, so a full-precision transformer could be cleaner on
palette. It could not be faster, and the rate alone keeps the model off the
corpus. The one image run off the grid (416224, before `canvas` walked to a
self-bucket) was the worst on palette, 0.618.
