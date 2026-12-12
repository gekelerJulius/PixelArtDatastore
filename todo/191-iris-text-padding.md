# 191. Train every Iris LoRA on the padded caption it is drawn with

* **Status quo** - Iris's trunk reads all 300 text slots in joint attention, and the mask stops only at the text
  adapter (iris3b `dit.py`: "The trunk's joint attention never consumes it"). So the zero padding is input. Every
  trainer here calls Iris with the real tokens only: `pad.gen.iris.forward` (gen/train, eam_train, distill, dpo,
  rollout, dmd), `iris_caption`, `iris_common`, `iris_kd_cache`, `iris_teacher`. Every deploy sampler pads to 300
  (`pad/gen/draw.py`, `iris_palsample`, `iris_lora`'s sampler). Real tokens alone move base Iris's velocity by
  |dv|/|v| 0.16 / 0.37 / 0.25 / 0.17 at t 1 / 0.8 / 0.5 / 0.2 and Turbo's by 0.75 / 0.73 / 0.59 / 0.24 (4 scene128
  prompts, 768^2). Plain Turbo drawn unpadded is cell-sized colour noise everywhere; padded it is deploy's clean draw
  (2026-11-09; that is what cost turbo_dmd's first two runs).
* **Improvement** - one convention, padded, in training and drawing. A LoRA is then trained on the conditioning it is
  sampled with. Every LoRA so far learned to correct base Iris under the unpadded caption, and that correction is
  applied to a model that sees the padded one. **Yardstick:** scene128 bench (pixel_ens, SigLIP, KID, R@1) of a scene
  LoRA retrained padded against `iris_scene_k2` at matched hours. First, the 10-minute check: draw `iris_scene_k2`
  and h18 *unpadded* at deploy and bench that against padded. If unpadded wins, the gap is real and costs nothing to
  close at draw time.
* **Code ready** - partial. `iris.forward(..., pad=True)` exists, and turbo_dmd's generator uses it. Flipping the
  default changes every trainer, and the DMD real score (`iris_scene_k2`, trained unpadded) must stay unpadded until
  it is retrained.
* **Time** - the draw-time check is ~20 min of card. A padded scene LoRA is the same 4 h the current one took.
