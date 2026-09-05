# Where we write code a dependency could write for us

An audit of `pad/` against the CLAUDE.md rule *"prefer a well-used, documented
dependency over our own code"*. Ranked by lines a swap would delete, discounted
by how likely the swap is to be worse than what is here.

Read the last column first: several rows exist to record that the swap was
considered and is **not** worth making, so it does not get re-litigated.

**This is a closed record, taken on 2026-08-29 against `pad/` at 5.6k lines**,
and the line counts in the table are as of that day. `pad/` is 10.8k lines now
and two modules postdate it entirely (`verify.py`, `finetune.py`), neither
audited. One row has moved far enough to invalidate its own measurement:
**`browse.py` is 2,399 lines, not the 421 that "437 lines vs 421" was measured
on** - the Flask experiment compared two versions of a module a fifth of the
current size, so row 1's rejection is not evidence about the module as it
stands today. Nothing else in the table has changed by more than a few hundred
lines, and every *verdict* below was settled by a benchmark rather than by a
line count.

| # | Where | What we hand-rolled | What a replacement must offer | Verdict |
|---|---|---|---|---|
| 1 | `pad/browse.py` (421 LOC, all of it) | An HTTP server, a router, query-arg parsing, pagination links, HTML escaping and every page as an f-string; 60 lines of CSS inline | Routing + query params + templating with **no build step and no deploy story**; startup under ~0.3 s (it is `pad browse`, not a service); must stream image bytes from arbitrary on-disk paths; must keep the "one process, localhost, no auth" model. Realistically **Flask + Jinja2** (Starlette/FastAPI drag in uvicorn and an async story we don't want). | **Worth doing.** ~120 LOC of routing/escaping/pagination goes; the page bodies become templates that are actually editable. The module docstring's "a web framework would be a deploy story" was true of FastAPI, not of Flask. |
| 2 | `pad/scrape.py:55-140` (~110 LOC) | `_opener` + proxy wiring, `throttle` with a global lock and a per-host `_last` dict, `get` with retries/backoff/dead-host counters, latin-1 header quoting, `_Imgs(HTMLParser)` | One client with: per-host connection pooling, proxy config, timeouts, HTTP/2, correct header encoding (**httpx**); declarative retry/backoff on 429/5xx (**tenacity**, or `urllib3.Retry`); a thread-safe per-host rate limiter (**pyrate-limiter**, or keep ours — it is 8 lines); an HTML parser that survives real-world markup and gives CSS selectors (**selectolax** — 10x lxml, or `beautifulsoup4`). | **Worth doing for httpx + selectolax.** Keep `throttle` and the dead-host counter: no library does "stop paying the timeout for a host that has never once answered", and that rule is what makes the 2012 reddit archive tractable. |
| 3 | `pad/caption.py:110-230` (~120 LOC) | `_load` VRAM juggling, `BitsAndBytesConfig` + `llm_int8_skip_modules` workaround, two chat-template dialects tried in a try/except, per-backend batching, `keep_alive: 0` unloading | One OpenAI-compatible server for **every** captioner, the way `attrs.py` already talks to llama-swap: model swapping on demand, NF4/AWQ within 12 GB, and it must serve **Florence-2** and **JoyCaption** (this is the blocker — vLLM covers LLaVA-family, Florence-2 support is patchy). | **Worth doing if Florence-2 can be served.** Deletes `_hf_chat`, `_load`, the bitsandbytes and einops deps, and the whole "who owns the card" problem, which is currently solved three different ways (`_loaded.clear()`, `keep_alive:0`, `attrs.unload()`). If Florence-2 cannot be served, do not split the difference — keep it as is. |
| 4 | `pad/dupes.py:20-50, 78-95` + `pad/outliers.py:isolation` (~80 LOC) | Banded LSH blocking for 64-bit Hamming; two near-identical chunked all-pairs GPU matmuls (one for pairs, one for kNN isolation) | **faiss**: `IndexBinaryFlat`/`IndexBinaryHash` for exact Hamming *range* search, `IndexFlatIP` (+GPU) for cosine — crucially `range_search`, not just top-k, because the duplicate rule is a threshold not a rank; 680k×1152 fp16 resident; incremental `add` so the index survives between runs. | **Worth doing.** This is the one place where the hand-rolled version is also the *slower* one, and the banded-LSH correctness argument in the docstring is a thing we'd stop having to defend. Note `sqlite-vec` is already here and is not the answer — the comment in CLAUDE.md about `NOT IN (SELECT ...)` is the same finding. |
| 5 | `pad/util.py` (85 LOC) | A module-global `ProcessPoolExecutor`, `RLIMIT_DATA` initializer, `BrokenExecutor` detect-and-recreate, a bounded ordered `tmap` | **loky** (`get_reusable_executor`): a persistent pool that resurrects itself after a worker dies, spawn-only, worker recycling that actually works on 3.12 — which is the exact `max_tasks_per_child` deadlock the `ponytail:` comment records. Must still accept a per-worker initializer for `RLIMIT_DATA`. | **Worth doing for `pool`/`imap`** (~40 LOC). Keep `tmap`: it is 12 lines, it is *bounded* (loky's `map` buffers the whole generator), and the bound is load-bearing — the callers iterate whole archives. |
| 6 | `pad/status.py:20-70` (~60 LOC) | `pgrep`/`ps -o etime`/`awk /proc/PID/status` shelling out through `sh()`, plus `systemctl show` parsing | **psutil** for pid lookup, `create_time`, `memory_info().rss` — cross-checked, no string parsing, no `[p]ad` pgrep-matches-itself trap. It does **not** cover cgroup v2 `memory.current`/`memory.max` for a systemd scope, or the oomd journal scan, so those stay as shell. | **Half worth doing.** Removes the three most fragile `sh()` calls; keeps the two that are genuinely systemd-shaped. |
| 7 | `pad/embed.py:108-127` (~25 LOC) | Length-sorted batching, manual left-pad last-token pooling, manual L2 norm | **sentence-transformers**: must support Qwen3-Embedding-0.6B *and* SigLIP2 under one loader, honour last-token pooling, not re-download the 680k-vector model under a different cache key, and not pin a torch version against ours. | **Not worth it.** 25 lines against a large dependency that would then own model loading for both towers. The `_load` VRAM-eviction logic would have to survive anyway. Revisit only if a third text model appears. |
| 8 | `pad/cli.py` (533 LOC, ~60 of it wiring) | `add_<name>`/`cmd_<name>` pairs, a `COMMANDS` dict, a `parser()` that walks it | **click** or **typer**: flags from type hints, help from docstrings, one decorator per command instead of two functions and a dict entry. Must keep lazy imports (`pad stats` cannot pay 4 s for torch) — typer's type-hint scanning at import time is a risk here. | **Not worth it.** The 60 lines it would delete are the only 60 lines a new command touches, and they are already the thing CLAUDE.md documents. The other 470 lines are presentation and would not move. |
| 9 | `pad/groups.py:53-290` (~240 LOC) | `_bands`, `_cells_only`, `_tile`, `_snap`, `_grid`, `_plausible`, `_uniform_cells` — sprite-sheet grid detection from first principles | Nothing on PyPI does "find the sprite grid in a sheet". The nearest pieces: `scipy.ndimage.label`/`find_objects` would replace `_bands` (~15 LOC), and an FFT autocorrelation would estimate the pitch that `_tile`/`_snap` derive by hand. | **Keep.** The autocorrelation swap would lose the exact-divisor snapping, and every constant in this module has a bug written next to it. `_bands` → `scipy.ndimage` is the only defensible micro-swap and saves 15 lines. |
| 10 | `pad/clean.py:66-140` (~75 LOC) | `recover_palette` (greedy frequency merge), `_assign` (KD-tree), `refine` (sorted-slice medians), `quantize` | A quantizer that takes a **distance threshold, not a fixed k** (the whole point: how hard to merge is read from the JPEG quant table); is **alpha-aware**; returns the palette, not just the indexed image; and handles 8192² in ~1 s. `libimagequant` (pngquant's engine) is the only real candidate; Pillow's `quantize` and `scipy.cluster.vq.kmeans2` are both fixed-k. | **Keep, but check libimagequant once.** If its `max_colors` + quality-window API can be driven from `merge_distance`, this deletes 75 lines of the most delicate numerics in the repo. If it only takes a colour count, it is the wrong shape and the answer is no. |
| 11 | `pad/outliers.py:measure` (~40 LOC) + `_robust` | 12 colour/structure statistics in one vectorised pass; median/MAD/percentile-range robust scale | `scikit-image` (`rgb2hsv`, `shannon_entropy`), `scipy.stats.median_abs_deviation`, `sklearn.preprocessing.RobustScaler`. | **Keep.** One masked pass over the array beats three library calls that each re-convert it, and `_robust`'s "widest of three estimates" exists because MAD alone collapses to zero on this corpus — no library does that. `scipy.stats.median_abs_deviation` would replace one line of the three. |
| 12 | `pad/db.py:145-155` | The `ALTER TABLE` list next to `SCHEMA` | **alembic** / **yoyo-migrations**: versioned, reversible migrations. | **Keep, explicitly.** One line per column against a migrations directory, a version table and an env.py, for a single-file database with one developer. CLAUDE.md already says so; this row exists so it is not proposed again. |
| 13 | `pad/scrape.py:reddit_dump` | `subprocess.Popen(["zstd", "-dcq", path])` | **zstandard** — in-process streaming decompression, no `zstd` binary on PATH, and random access if we ever want it. | **Keep** (already marked `ponytail:` in the source). One subprocess line against a new dependency, and the streaming read is all we need. |


## Measured outcomes

Every row above that said "worth doing", "half worth doing" or "check once" was
installed and benchmarked against the real store on 2026-08-29. Four were
adopted, four rejected. The measurements, so none of this is re-argued:

| # | Candidate | Measured | Outcome |
|---|---|---|---|
| 4a | **faiss** for `dupes.near` | 20k rows: hand-rolled 29.7s and 24.9M candidate tuples in RAM, faiss 0.06s. Bit-identical pair set. | **Adopted.** The banded LSH was not just slower, it was unbounded — a 7-bit band is not selective on a corpus this repetitive. |
| 4b | **faiss** for `dupes.semantic` | 100k vectors: torch GPU fp16 **1.00s**, faiss-cpu **111.7s**. | **Rejected.** faiss has no GPU `range_search`, and the threshold query needs one. The audit's claim that faiss wins here was wrong. |
| 5 | **loky** for `util.pool` | Identical reuse (6 pids over 4 chunks) and overhead. Enforces `RLIMIT_DATA`; survives a `SIGKILL`ed worker *and* a `MemoryError` without the caller rebuilding the pool. | **Adopted.** Same speed, less code, and it heals where the hand-rolled pool went permanently broken. |
| 6 | **psutil** for `status.procs` | Already a hard dep of `accelerate`, so free. Replaces `pgrep` and `ps -o etime`. Has **no VmHWM field**, so peak RSS stays a `/proc` read. | **Adopted in part.** Kills the `[p]ad` pgrep-matches-itself trap. |
| 2a | **httpx** for `scrape.get` | 20 small files from one CDN host: urllib **237.1 ms** median, pooled httpx **29.6 ms**. `_opener()` built a fresh opener per request, so every one of 1.25M downloads paid a full TCP+TLS handshake. | **Adopted.** 8x — and not for any reason the audit gave. |
| 2b | **selectolax** for `scrape.parse` | 2.7x faster (26.8 → 9.8 ms/page), identical output, identical on every malformed-markup case tried. | **Rejected.** Parsing is 27 ms against a 1.5 s per-host throttle, so the speed is invisible, and the stdlib already does it correctly. |
| 1 | **Flask + Jinja2** for `browse.py` | Byte-identical pages. **437 lines vs 421** — 7 route decorators replace one dispatch chain. 60 thumbnails: stdlib 85 ms, Flask 123 ms. | **Rejected.** The audit's "~120 LOC saved" assumed a Jinja rewrite that only *relocates* lines into new template files. It did expose a real bug: the stdlib router returned **200** for unknown paths, rendering the index. Fixed in place. |
| 10 | **libimagequant** for `clean.recover_palette` | Ground truth (40 sprites, known palettes): ours **40/40** exact at q95 and 36/40 at q80; liq **4/40** and **0/40**. Handed the true colour count it still reaches only **26/40**. 3-5x faster. | **Rejected.** It optimises perceptual quality at a colour budget; we need "merge back to the palette this was drawn with". The shape mismatch the row predicted is real and it costs accuracy. |
| 3 | **vLLM** for the captioners | Not installed. JoyCaption (`LlavaForConditionalGeneration`) is native, but Florence-2 is plugin-only (`bart-plugin`), and `wd-tagger` is a timm classifier that no LLM server can host. | **Rejected** on this row's own stated condition. Both keep the transformers path and `_load`'s VRAM juggling alive, so nothing structural is deleted — and vLLM's ~90% VRAM pre-allocation would fight the embedders for the same 12 GB. |

Two findings that are about the code, not the dependencies:

* **`pad dupes` does not scale at its current thresholds, whatever runs it.**
  At phash distance 8 the corpus has 40.7M pairs at 200k rows — superlinear, so
  roughly 1.6B at 1.25M rows. `semantic` at cosine 0.95 gives 78M pairs at only
  100k vectors. faiss makes the *search* cheap; it does not make the answer
  storable.

  **Fixed**, and not by a threshold: the pairs were never the answer.
  `dupes.record` now runs a streaming union-find (`dupes.components`) and
  stores one row per duplicate image against the lowest id in its group —
  n-1 rows instead of n(n-1)/2, with nothing but one label per image held
  in RAM. `groups._components` delegates to the same function, so
  `cluster_variants` stopped materialising its edge list too. The
  thresholds are now a recall question, not a capacity one.
* The Flask experiment found the `/nope/x` → 200 routing bug. Fixed without Flask.

## What the original ranking got wrong

Three of the four top-ranked rows did not survive contact with a benchmark, and
the one unranked "check once" row (#10) produced the clearest rejection of all.
The two adoptions that mattered most — faiss on the Hamming path, httpx on
connection reuse — both won for reasons the audit did not state.

## Original recommendation, kept for the record


1. **faiss** (#4) — the only swap that makes the code both shorter *and* faster.
2. **httpx + selectolax** (#2) — deletes the retry/backoff/parser code, keeps the
   two throttling rules that are genuinely ours.
3. **Flask + Jinja2** (#1) — biggest single line count, lowest risk, and it makes
   the review UI something you can change without counting quotes.

`loky` (#5) is a close fourth and is a one-import change.
