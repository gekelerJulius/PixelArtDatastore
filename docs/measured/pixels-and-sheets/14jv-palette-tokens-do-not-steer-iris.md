# § 14jv. Palette tokens appended to Iris's text stream do not steer it: given against no palette moves the output onto the given palette by +0.00005 (2026-10-20)

Gate 4 of [the first approach](../../generation/first-approach.md), run
alone after § 14jt's head failed its kill-gate (owner, 2026-10-20).
`probes/iris_lora.py pal --gate`. It uses § 14js's 8,526 crops and 256
held-out crops, with k = 4 and the empty prompt.

**The arm.** It trains three things for 900 s (639 steps at batch 2, card
100%, ~199 W, 10.8 GB):
* LoRA r = 64 on every block Linear;
* § 14jt's centred head, warm-started from its `head/last.pt`;
* `PalTok`.

`PalTok` turns the crop's palette into 1 + 64 tokens appended to Iris's
text stream through a `y_embedder` forward hook. There is one token per
colour slot, built from Fourier(RGB) and the colour's pixel share, plus one
for the colour count. Their positional rows are zero, so they are told apart
by content and rope alone. The trunk is joint attention over text and image
and never masks, so it reads these tokens the way it reads text. Each
condition is dropped on 25% of training crops. The loss is MSE + λ CE, with
λ fitted on grad norms (0.054).

**The kill-gate.** Each held-out crop is noised to t = 0.5 and denoised
twice:
* once given another crop's palette;
* once with the palette slots set to "none".

The score is the share of output pixels (the head's per-channel argmax) that
land on the given palette. Given minus none had to reach ≥ 0.3.

**It fails: +0.00005 [+0.000005, +0.0001], against the 0.3 needed.**

| | given palette | no palette | diff |
|---|---|---|---|
| step 20, smoke, 16 crops | 0.059 | 0.059 | +0.000 |
| step 639, 900 s, 256 crops | 0.060 | 0.060 | +0.00005 [+0.000005, +0.0001] |

**The probe is not blind.** The tokens trained, with norms moving from the
~1.0 init to 1.4–1.7. They reach the output: 30% of crops change between the
two conditions. The mean |difference| per crop is 0.00008, though, and it
has no direction. The model reads the palette as a perturbation and draws
the colours the noisy image already holds.

**What did move is the readout, not the conditioning.**

| t | exact | partition | joint exact (argmax over the given palette) | on own palette |
|---|---|---|---|---|
| 0.02 | 0.412 | 0.891 | 0.800 | 0.435 |
| 0.1 | **0.390** | 0.834 | **0.774** | 0.416 |
| 0.3 | 0.316 | 0.756 | 0.734 | 0.344 |
| 0.5 | 0.279 | 0.692 | 0.695 | 0.304 |

Against § 14jt at t = 0.1:
* raw exact is 0.390, against the frozen-body head's 0.277 and `mse`'s 0.258,
  but still under the 0.443 modal baseline;
* the partition is 0.834, against `mse`'s 0.842.

The joint readout scores the head's three channels together over the
crop's own palette, so every pixel is a colour that exists. That lifts exact
to 0.774, well above the modal bar. It needs nothing from the tokens: given
and none would read the same through it, because the logits are the same.
It is the readout constraint the owner's win rule already gives `mse`
("MSE + LoRA snapped to the given palette"), and that comparison was not run
because the gate failed first.

**Reading it.** A palette has to be written into the drawing, and 900 s of
LoRA did not teach the trunk to attend to tokens it has never seen
carrying colour. Whether more steps would is the unasked question. The
budget was the gate's. What the run does show is that the exact-colour gain
on offer comes from constraining the readout to a given palette, and any
arm can do that.
