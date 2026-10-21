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
