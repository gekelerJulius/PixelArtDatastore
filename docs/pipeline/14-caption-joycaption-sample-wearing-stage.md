# 14. `caption-joycaption` — a sample wearing a stage's clothes


~5s an image, and it held **1,036,009 rows it was never going to finish** (68
days). Being last while writing a `captions` row also made it the single edge
that forces `EMPTY_TTL` to be a clock instead of invalidation by dependency: it
feeds `align`, `embed-text` and `attrs`, all of which are above it.

`pad bench caption` picked it over `qwen3-vl:8b` on an eval set that could not
resolve the difference, and that measurement was of the ollama Q4 path
(docs/measured/captioners.md § 2b) — the same weights through llama.cpp at Q8 are 25x
faster and score above both (§ 2c). So its successor is already measured. It
runs deliberately now, keeping the ordering that made it worth running:

```
pad caption joycaption --untitled-first --limit 5000
```

`--untitled-first` is `pipeline.UNTITLED_FIRST`, and the reason is unchanged:
an image whose source gave it a title already has the one description that
outranks every model, so the 5s calls go to the rest.
