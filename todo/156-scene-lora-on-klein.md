## 156. Build steps 3, 4 and 6: the scene LoRA on klein-4B, its reference conditioning, the handoff

* **Status quo** - nothing trained. The base is FLUX.2 [klein] 4B
  ([why the split falls where it does](../docs/generation/why-split-falls-where.md)).
  The one challenger the docs held open, `Z-Image-Edit` with multiple
  references, is not released: Tongyi-MAI's Hugging Face lists Z-Image and
  Z-Image-Turbo only (checked 2026-10-19), so klein stands.
* **Improvement** - a LoRA on `gen_set_scene` (153), quality-ramped on
  `pix_conf` and `reject_p`, bucketed at native size times 8 (6 where 8
  will not fit 1024; scenes over ~170 px native have no grid-safe scale,
  § 14jn), snapped through `clean`; a **sprite arm** in the same
  run on `sprite-anneal` (the baseline 157 must beat, and if it is good
  enough, 157 is not built); a **grid snap inside the sampler** benched
  against `clean` afterwards (kept if on-grid rises and prompt cosine does
  not fall);
  then reference conditioning on 155's pairs, crops first; then the handoff
  (a sprite model's RGBA, NEAREST-upscaled by an integer, with `pixel_scale`
  in the prompt). Yardsticks, all from `pad bench gen` (92): grid integrity
  after `clean` beats base klein on the same prompts, prompt cosine does not
  fall, and identity retention is quoted as a fraction of the cosine between
  two real frames of one animation.
* **Code ready** - no. Kill-gate before booking the run: 200 steps on the
  4070 at 512 under bf16 autocast, read with `nvidia-smi` beside the rate,
  so the run's length is a number and not a guess. Checkpoints on the
  30-minute clock (`last.pt`, `best.pt` on the intermediate eval).
* **Time** - unmeasured until the kill-gate (~1h). Waits on 153 and 92.
