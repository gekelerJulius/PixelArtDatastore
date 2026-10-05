## 121. Retire the `embed-text` stage: nothing in the pipeline reads `emb_text`

* **Status quo** — `embed-text` writes Qwen3-Embedding vectors of every
  caption, 4,071,540 pending on 2026-10-05 (~10h of card at ~116 rows/s), in
  the GPU lane's strict priority ahead of `artist-focus` and `attrs`. Its
  readers are `pad search --on emb_text`, the manual `pad dupes` semantic
  mode and `pad outliers --iso`'s `cap_iso`, which `suspects` skips; default
  search reads `emb_image` through the `pixel_nouns` text tower (§ 14hh).
  `attrs` deletes a row's vector on every re-merge, so it re-pends forever.
* **Improvement** — take it out of `pipeline.STAGES`, keep the table and
  `embed.run_texts` (so `pad embed text` can fill it on demand for the
  three manual readers), and say so in `docs/pipeline/10-...md`. Yardstick:
  the GPU lane's share of time on the LLM stages (`./status.py` over an
  hour) rises by `embed-text`'s share, and no test or stage fails.
* **Code ready** — one line out of `STAGES` plus the doc; check
  `tests/test_pipeline.py`'s stage list.
* **Time** — ~20 minutes. Owner's call, because it ends a vector table's
  growth; the one argument against is a future text-side retrieval, which
  would read the pixel_nouns tower, not this model.
