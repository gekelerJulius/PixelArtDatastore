# 172. Re-caption the rows whose qwen3-vl input changed, if the A/B says it is worth it

* **Status quo** - since 2026-10-22 `caption.run` sends qwen3-vl the image
  composited onto black (`prepare(bg=True)`) and shrinks one over
  `LLM_MAX_PX` with the model's own bicubic (`caption.cap`), where it had
  `convert("RGB")` (the junk under alpha=0 and every glow at full strength)
  and a NEAREST thumbnail at a non-integer factor (dropped rows and columns).
  Arrivals get it. The 1,391,074 scene rows already captioned do not: 11.5%
  are over 768 after `clean` (~160k) and 17.8% have transparency (~248k),
  on a 1,000-row sample.
* **Improvement** - re-caption a subset only where the paired A/B
  (`probes/caption_input.py`, 507 ruler rows whose input differs) puts the
  low end of the subject-hit gain's 95% CI above zero for it. Yardstick: that
  CI per subset (over-cap, transparent), then the same ruler on a 300-row
  sample of the re-captioned rows. A subset whose CI straddles zero is not
  re-run. If the whole difference sits below zero, the two changes are
  reverted instead.
* **Code ready** - yes: the probe, and a re-caption is clearing the rows'
  `caption-qwen3-vl` result through its pending predicate. Not written: the
  one UPDATE that re-pends a subset (and clears `aligned_at`, as every caption
  writer does).
* **Time** - the A/B is ~5 min of card. **Not queued**: its 2026-10-22 run
  died at the first request, qwen3-vl unable to allocate a CUDA buffer
  beside the owner's chain-y, and the owner has the card for development
  until further notice. When it is free:
  `./gpu-job.sh caption-input env -u PYTHONPATH PYTHONPATH=$PWD .venv/bin/python probes/caption_input.py`,
  with the pipeline's gpu lane still down (both want qwen3-vl's slots). Then ~13 h of card for the over-cap rows and ~21
  h
  for the transparent ones at 200 img/min.
