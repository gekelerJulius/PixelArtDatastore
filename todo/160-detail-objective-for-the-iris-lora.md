## 160. The Iris LoRA draws half the reals' detail: change the objective, not the step count

* **Status quo** - the projected sampler (§ 14jw) + tagged LoRA draws clean,
  on-grid, prompt-following pixel art at pixel C2ST 0.66 and SigLIP C2ST
  0.85, edge share 0.076 against its own prompts' reals' 0.156 (§ 14jx).
  Seven times the training (`s9000`) and every sampler knob tried (CFG 2,
  eta, shift 2 / 8) moved nothing or lost. MSE learns the conditional mean.
* **Improvement** - both critics at 0.5 within their intervals on the matched
  bench, edge share and background share at the reals', isolated-pixel share
  no higher than the reals' 0.051. Yardstick: `scratchpad/bar.sh` + the two
  C2STs on `tags2.json`, n = 64; a claimed tie is re-run at n >= 256 against a
  real-vs-real control, because at n = 64 the interval is +-0.1.
* **Code ready** - yes: `EDGE`/`DETAIL=map` and `ADV` in
  `probes/iris_caption.py`, both on the predicted x0 at t < 0.5, adaptive
  weights, instance noise, discriminator throttle at 0.9, NaN skip. Running
  as `chain-l` (1 h each from `s9000`, then the bench).
* **Time** - ~3 h of card for the two arms. If one helps: extend it, then
  combine. If neither: train on the dense two-thirds of the set, then the
  MaskGIT refiner (`probes/pix_render.py`, best pixel C2ST so far 0.634) on
  detail-matched targets, then rank or late-block unfreezing, and adversarial
  few-step distillation last (days).

**Decision tree, read off chain-l's two benches** (gaming flags first: an
edge gap above zero, isolated share over 0.051, or noisy pairs at a better
C2ST void an arm's win):
* **one arm closes >= half the edge gap** -> resume it from `last.pt` while
  it keeps improving at the 30-min evals; then the other term on top; then
  100 steps / CFG 4.5 on the winner; then 161 to certify.
* **both help a little** -> combined arm, 1 h; still short -> 162.
* **small canvases close, big ones do not** -> 162 (b), scale in the caption.
* **neither moves edge share** -> 162 (a), then 163 (the refiner), then 164
  (capacity), then 166; TODO 157 only after 166.
* **the discriminator saturates** (d_acc pinned at 0.9, generator term
  flat) -> raise the instance noise, not the weight; **it never learns**
  (d_acc ~ 0.5) -> no signal, rerun with less noise before reading it.

**Read 2026-10-21 14:00:** the map arm closed the pixel gap (0.513, inside
the real-vs-real floor) and took SigLIP 0.854 -> 0.689 in 1 h; the ungated
critic arm damaged the LoRA (§ 14jx). Branch taken: extend the map arm
(`chain-m`, benches at 2 h and 3 h), then `ROT=0` and map + gated critic
(`chain-n`). SigLIP is the gap left; if it stalls above the floor, the next
lever is the pref axis it reads (reward fine-tuning on the taste head,
first-approach.md's DiffusionNFT step), not more pixel-level loss.
