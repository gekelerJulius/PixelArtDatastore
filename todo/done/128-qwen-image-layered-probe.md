# 128. Is Qwen-Image-Layered any use on pixel art: as cut, as occlusion fill, or as augmentation?

* **Status quo** — every object label here is a visible-pixel mask. Moving a
  cut-out object (the owner's augmentation goal, entry 118) leaves a hole
  where it overlapped another, and nothing fills what an object hid.
  Qwen-Image-Layered (Qwen, 2025-12, a 20B MMDiT on Qwen-Image) decomposes
  an RGB image into RGBA layers and fills in the hidden parts. It is #4 in
  [object-hierarchy](../../docs/model-research/object-hierarchy.md).
* **Improvement** — a kill-gate on 50 images, answering three uses
  separately:
  * **(a) as a cut:** layers become an instance map, scored by `objects.match`
    against the graded cards. It needs to be right on ≥ 20 of the 25 that
    cards5 gets wrong to be worth a teacher pass.
  * **(b) as occlusion fill:** the owner grades the hidden region on 20
    overlap cases as plausible pixel art or not, with ≥ 14/20 to keep.
  * **(c) as augmentation:** this applies when (b) holds and the layers'
    pixels survive the medium. Snapping to the source palette changes
    ≤ 2% of opaque pixels by more than ΔE 5, and the alpha is 1-bit on the
    native grid after NEAREST down to `pixel_scale`.

  A use that fails its bar is a measurement in `docs/measured/` and not a
  run.
* **Code ready** — no. The diffusers pipeline (verify the class name and the
  quantised weights that fit 12 GB first), `objects.match`, `util.ci`, the
  deck's graded cards and `obj/fixed/` exist.
* **Time** — ~2h of work. The card time is the 50 images at phase 0's
  s/img. If that is over a minute, a corpus-wide pass (2.6M images, 5 years)
  is off the table whatever the score, and the model can only be a label or
  augmentation source on a few thousand images.

### The probe (`probes/layered.py`)

1. **Fit and rate.** Load the smallest quantisation that fits beside
   nothing on the 4070 (pipeline stopped), with CPU offload as the fallback.
   Time 4 layers at 640 on 5 images, with `nvidia-smi` beside it. Input:
   `caption.prepare`'s integer NEAREST up to near 640, which is how the
   model sees what it was trained on, and composited on one fixed backdrop
   (alpha is not a colour).
2. **Sample.** Take 25 student cards graded right with 2-8 objects, and 25
   that cards5 gets wrong: merged neighbours, a hat parted from its bearer,
   panels kept as subject, close-ups. Seed them in the SQL, as
   `probes/backbones.py` does.
3. **Score (a).** Treat each layer's alpha > 0.5, NEAREST back to native, as
   one instance, with the background layer dropped. Count it right when
   `objects.match` pairs every graded piece (or the fix in `obj/fixed/`).
   Report both halves with `util.ci`. The wrong half is the point: a
   teacher that copies cards5 adds nothing.
4. **Score (c).** On every opaque layer pixel, compute ΔE to the nearest
   source-palette colour, and how far the alpha edge is off the native grid.
5. **Score (b).** On the 20 cases where two objects overlap, write the
   occluded region's fill as a card with the original beside it, to be
   graded plausible or not at the end.
6. Write the numbers into this entry, add a ledger row in
   `docs/model-research/the-ledger.md` either way, and move the entry up or
   out.

**Killed, § 14ik (2026-10-13), at 8 of the 50 images by the owner's call.**
528 s/img with the card at 98% (GGUF Q3_K_M, CPU offload), so no corpus
pass. (a) 0/4 of cards5's wrongs [0.000, 0.602] against 0.80 with the bottom
layer as backdrop, 1/4 with an oracle choosing it; 0/8 pooled. (c) a median
33.1% of opaque layer pixels off the source palette by ΔE > 5 against 2%,
1 of 8 images inside the bar; the alpha does stay on the native grid (1.0%
half-covered cells). (b) was not dealt: its only consumer is (c). Entry 129's
third arm (FP8 on this model) goes with it.
