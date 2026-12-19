# 10. `embed-text` — description vectors


Qwen3-Embedding over the captions. Immediately after the first captioner
because it is cheap and only needs captions to exist.

No stage, head or gate reads these vectors (docs/measured/throughput.md
§ 14hh): default `pad search` goes through the `pixel_nouns` text tower into
`emb_image`, so `emb_text` serves only `pad search --on emb_text`, the manual
`pad dupes` semantic mode and `pad outliers --iso`'s `cap_iso`. **Retired
from `pipeline.STAGES` on 2026-10-05** (TODO entry 121, done) with 4,062,890
pending, ~10h of card ahead of the LLM lanes. The table, its `pg.PENDING`
predicate and `embed.run_texts` stay, so `pad embed text` fills it on demand.
Two uses are untested: caption-side search for named characters, and
`cap_iso` as a suspects feature. If either proves out, the stage should come
back in `pipeline.GATED`, where it would be ~0.6M rows rather than 4M.
