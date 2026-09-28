# Open questions


* Does `Z-Image-Edit` exist with multi-reference? If so, bench it against klein
  before the scene LoRA is trained, not after.
* Would a discrete model over palette indices (MaskGIT-style masked tokens)
  beat the DiT? It is on-grid and in-palette by construction, where the DiT
  earns validity after the fact through `clean`; it pays for that with a
  palette per image to condition on and an awkward vocabulary for alpha,
  dither and >16-colour art. Revisit only if the DiT's on-grid rate in
  [evaluation](evaluation.md) is poor.
* Which REPA target aligns sprites best? The stored vectors are pooled and serve
  REG only; the per-patch shortlist is priced in
  `docs/measured/throughput.md § 14fi`, and the bench that picks one is build
  step 5's ([sprite model](sprite-model.md#repa-supervision-a-small-encoder-on-the-fly-and-reg-from-the-store)).
* What `notpix` cutoff defines phase 3? Requires the review pass that
  [pipeline.md](../pipeline.md) says `notpix` was built to support — it is a
  ranking, and someone has to pick the line.
* Do asset-pack pairs recover cleanly from `meta`, and how many are there? This
  determines whether sprite-conditioned scenes are a real capability or a
  best-effort one.
