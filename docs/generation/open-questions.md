# Open questions


* ~~Does `Z-Image-Edit` exist with multi-reference?~~ Not released: Tongyi-MAI's
  Hugging Face lists Z-Image and Z-Image-Turbo only (2026-10-19), so klein
  stands. Re-check when TODO 156's run is booked.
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
* ~~What `notpix` cutoff defines phase 3?~~ Phase 3 is `gen_set_sprite_anneal`
  (TODO 153): a `pix_conf` cut tighter than the gate's, the certified
  `reject_p` cut (50) and the taste cut (86). `notpix` is one number with
  `medium`'s (§ 14de), so there is no second ranking to pick a line on.
* ~~Is there any phase-1 data?~~ Phase 1 is dropped (owner, 2026-10-19,
  done/154): the gated pool is 5.86M rows, its non-pixel data was the medium
  gate's rejects and is purged, and breadth comes from the text encoder,
  REG/REPA and scene crops ([sprite model](sprite-model.md#curriculum-a-quality-anneal-no-phase-1)).
* Is the sprite model needed at all? klein on integer-upscaled sprites,
  snapped by `clean`, is the baseline it must beat (156's sprite arm). The
  VAE alone keeps the drawing at 8x on palettes 16+ levels apart and loses
  close-shade ramps (§ 14jn), so that third is the sprite model's case.
* PixelDiT's two levels or a plain transformer with U-shaped skips under
  x-prediction (PixelU)? Both run in TODO 157's kill-gate.
* Does snapping klein's estimate onto the grid during sampling beat `clean`
  afterwards? A `pad bench gen` arm (156).
* Do asset-pack pairs recover cleanly from `meta`, and how many are there?
  Almost none can: OpenGameArt is 12,245 live rows (2026-10-19) and the game
  subs' screenshots were retired (§ 14jk). Sprite-conditioned scenes rest on
  crops and on whatever TODO 155's count finds, so they are best-effort.
