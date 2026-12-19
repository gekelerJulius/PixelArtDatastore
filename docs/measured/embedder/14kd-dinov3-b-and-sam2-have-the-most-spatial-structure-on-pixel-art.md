# § 14kd. On pixel art, DINOv3-B has the most spatial structure for scenes and SAM2.1-S for sprites, while SigLIP2 has a third as much (2026-10-23)

Kill-gate 2 of [the student architecture](../../generation/student-architecture.md):
which frozen encoder should REPA align to, or should REPA be ruled out?

The criterion comes from iREPA ([2512.10794](https://arxiv.org/abs/2512.10794)).
REPA's gFID followed the spatial self-similarity of the target's patch tokens
across 27 encoders (|r| > 0.85), and did not follow linear-probe accuracy
(|r| 0.26). Its metric is LDS: the mean cosine between patch tokens closer than
half the grid side, minus the mean cosine between tokens farther apart.

**Setup.** `probes/encoder_lds.py`, run on CPU cores 8-19.

* **Images:** the 128 held-out scenes (`scratchpad/scene128`) and sprite_gate's
  first 256 eval sprites (<= 128 px).
* **Input:** each image is enlarged by integer NEAREST past the encoder's side,
  then the encoder's own bilinear resize finishes it to its square input.
  That is sprite_gate's REPA target path.
* **Tokens:** the last hidden state's patch tokens, with CLS and registers
  dropped.
* **Floor:** `pixels`, the raw 16 px RGB patches. An encoder that does not beat
  it adds no structure.

The table quotes the mean LDS ± its standard error over images.

| encoder | scenes | sprites |
|---|---|---|
| pixels (floor) | 0.0084 ± 0.0037 | 0.0067 ± 0.0022 |
| DINOv2-S | 0.1114 ± 0.0048 | 0.1078 ± 0.0030 |
| DINOv2-B | 0.1053 ± 0.0044 | 0.1012 ± 0.0028 |
| DINOv3-S | 0.1117 ± 0.0028 | 0.1079 ± 0.0017 |
| **DINOv3-B** | **0.1278 ± 0.0034** | 0.1186 ± 0.0020 |
| SigLIP2 so400m (ours) | 0.0468 ± 0.0010 | 0.0443 ± 0.0008 |
| **SAM2.1-S** (Hiera trunk) | 0.1208 ± 0.0046 | **0.1273 ± 0.0025** |

**What it says.**

* **REPA is not ruled out.** Every DINO and SAM encoder has 13-19x the
  floor's structure on our images, even though all were trained on photos.
* **SigLIP2 is the wrong target, although it is our embedder.** It has a
  third of DINO's structure, and iREPA's correlation predicts that is the
  weaker alignment target. SigLIP's patch tokens are trained through a pooled
  contrastive head, so this is the expected direction.
* **The ranking is close at the top.**
  * Scenes: DINOv3-B leads DINOv2-S by 0.016, about 3 standard errors
    (unpaired), and SAM2.1-S by 0.007, inside the noise.
  * Sprites: SAM2.1-S leads DINOv3-B by 0.009.
* **For scenes, the priority, REPA's target is DINOv3-B.** SAM2.1-S is the
  alternative if a sprite arm wants one.
* **Size is not structure.** DINOv2-B is below DINOv2-S. This matches iREPA,
  where SAM2-S beat encoders that score far higher on ImageNet.

**Caveats.**

* LDS's radius is half the grid. The grids differ: 14 tokens for pixels and
  DINOv3 at 224/16, 16 for DINOv2 at 224/14, 27 for SigLIP2 at 384/14, and
  the Hiera trunk's last stage for SAM at 1024. So "near" spans a different
  number of image pixels per encoder.
* The plan's Iris-LoRA hidden layers were not measured. That needs the card,
  and the KD arm reads Iris directly.
* **LDS ranks targets. It does not show REPA pays on this data.** That is
  chain_gate's `d768x12p4_repa` arm (DINOv2-S, on sprites, at equal
  wall-clock). PixelREPA ([2603.14366](https://arxiv.org/abs/2603.14366))
  also found plain REPA hurting late on data that varies in pixels but
  clusters in meaning. Pixel art fits that description: recolours sit at
  cos 0.99.
