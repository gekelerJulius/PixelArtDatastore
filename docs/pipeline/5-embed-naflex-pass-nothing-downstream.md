# 5. `embed-naflex` — a pass nothing downstream read


SigLIP2-NaFlex does retrieve better than SigLIP2 at a sprite's own aspect ratio
(`pad/bench.py`). Nothing was reading it. `notpix`, `dupes`, `split`, `align`,
`neighbours`, the outlier scores and every probe in `facets.py` are all on
`emb_image`; `pad search` already defaulted to `emb_image`; `browse.similar()`
was the only caller left and is repointed. So the stage was a second full
encoder pass over 1.18M images — **~5.3h and 5.4GB of vec0, re-run in its
entirety after every re-clean and re-split** (§ 34 re-pended 216,887 rows on
it, entry 38 another 150,664) — to serve one page that `emb_image` serves.
`IMAGE_MODELS["naflex"]` stays, so a bench can still score it, and `--on
emb_naflex` still answers for the rows that have a vector.
