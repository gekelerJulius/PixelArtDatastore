# Open questions


* Does `Z-Image-Edit` exist with multi-reference? If so, bench it against klein
  before the scene LoRA is trained, not after.
* Would a discrete model over palette indices (MaskGIT-style masked tokens)
  beat the DiT? It is on-grid and in-palette by construction, where the DiT
  earns validity after the fact through `clean`; it pays for that with a
  palette per image to condition on and an awkward vocabulary for alpha,
  dither and >16-colour art. Revisit only if the DiT's on-grid rate in
  [evaluation](evaluation.md) is poor.
* Is SigLIP2 or DINOv3 the better REPA target for sprites? `pad bench embed`
  answers this; the vectors for the former are already stored.
* What `notpix` cutoff defines phase 3? Requires the review pass that
  [pipeline.md](../pipeline.md) says `notpix` was built to support — it is a
  ranking, and someone has to pick the line.
* Do asset-pack pairs recover cleanly from `meta`, and how many are there? This
  determines whether sprite-conditioned scenes are a real capability or a
  best-effort one.
