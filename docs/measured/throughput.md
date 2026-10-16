# Throughput, serving, and the card

Part of the measurement log; [the topic map](README.md) is one level up.

**One section is one file under [throughput/](throughput/); this file is the list.**
A section id is permanent and cited from the code, so a new section is a new file here under the next free id, and a wrong number is corrected by a later section, never by editing an old one.

| § | Claim |
|---|---|
| [7](throughput/7-a-repeated-line-prompt-crashed-llm.md) | A repeated line in the prompt crashed the LLM, and the lane hid it |
| [8](throughput/8-the-vision-captioner-running-44-rate.md) | The vision captioner ran at 44% of its rate (concurrency) |
| [14](throughput/14-why-attrs-7-1-calls-min.md) | Why `attrs` was 7.1 calls/min — **superseded by § 14g** |
| [14b](throughput/14b-the-e-cores-free-bench-can.md) | The E-cores are free, and a bench can run on them |
| [14c](throughput/14c-the-attrs-call-prefill-bound-decode.md) | The `attrs` call's token counts (1110 in, 131 out) — **"prefill-bound" corrected by § 14g** |
| [14f](throughput/14f-the-captioner-running-third-cpu.md) | The captioner ran a third of its layers on the CPU: 85 -> 200 img/min |
| [14g](throughput/14g-attrs-asking-35b-cpu-8b-card.md) | `attrs` on an 8B on the card instead of a 35B on the CPU: 9.2x, no accuracy paid |
| [14h](throughput/14h-the-re-tag-pass-card-limit.md) / [14i](throughput/14i-the-re-tag-landed-chain-behind.md) | The re-tag pass, and the two ceilings behind it |
| [14q](throughput/14q-the-caption-server-aborts-every-16.md) / [14s](throughput/14s-the-abort-fixed-upstream-sixteen-days.md) | The caption server's abort was fixed upstream; the rebuild was worth 1.26x |
| [14aa](throughput/14aa-the-conditional-unload-worth-3-5s.md) | The conditional unload is 3.5s a chunk, 1.50% of the stage |
| [14ai](throughput/14ai-attrs-127-rows-min-viewpoint-constant.md) | `attrs` is 127 calls/min (the caption-only prompt is 2.04x); `viewpoint` is a constant; entry 8's cut is dead |
| [14cc](throughput/14cc-the-stack-updated-end-end-neither.md) | llama.cpp at master is 2.7% slower; the venv upgrade is flat and vector-identical |
| [14dd](throughput/14dd-dither-aa-paying-same-decode-twice.md) | `dither` and `aa` decoded the same file twice: one stage is 1.35x, answers identical |
| [14de](throughput/14de-notpix-second-pass-number-medium-already.md) | `notpix` recomputed what `medium` already had (1.2e-07 apart) — and `stats.notpix` is stale on 28.5% of rows since the § 14l re-embed |
| [14dj](throughput/14dj-entry-15-literals-first-1-12x.md) | Entry 15: literals-first prompt 1.12x and +0.023 [+0.006, +0.042] subject — adopted; no-schema 1.19x, -0.011 [-0.028, +0.005] — declined |
| [14dp](throughput/14dp-entries-59-60-medium-gate-retired.md) | Entries 59/60: the medium gate retired 16,439 on 104/104 cards (lb 0.965), its cohort only; every scraper clears 100 gated/h but Pixilart's repeating listing (384/h) |
| [14dq](throughput/14dq-entry-61-nothing-scraper-fails-lost.md) | Entry 61: transient failures retried a day later (749 backfilled from the logs); Spriters zips land ~149 images apiece; Pixilart 3.0x on curl_cffi with no cool-down |
| [14dr](throughput/14dr-entries-62-63-pipeline-10k-images.md) | Entries 62/63: four lanes with turns in the CPU pair, `medium` off the card, 14 pool workers at one thread each, `stats` 2.05x identical on OpenCV's median, `embed-image` 47->60 img/s on prep threads; CPU idle 55% -> 6.6% and the captioners' gate open |
| [14eq](throughput/14eq-the-per-file-pass.md) | The per-file pass: `clean` measures, signs and splits what it wrote; pending selects 20-200x faster via `dupes.first`; `embed-image` 12 -> 20.5 img/s (card 4-9% -> 55-100%); vector load 44x on binary COPY |
| [14fi](throughput/14fi-repa-targets-priced.md) | TODO 90: REPA's per-patch target on the fly - DINOv2-S/DINOv3-S ≤3.3% of a 300M DiT step, NaFlex-64 7.6%, only SigLIP2 @384 (61.7 img/s, the § 14v ceiling) halves it; a cached grid is dominated |
| [14hh](throughput/14hh-a-caption-chunk-paid-five-seconds-to-be-picked.md) | The captioners paid ~5s a 256-row chunk to be picked - wd-tagger 28 rows/s against a 58 img/s forward - and now take 4 and 8 chunks a call; `emb_text` has no pipeline reader and held 4.07M pending (~10h of card) ahead of the LLM lanes (2026-10-05) |
| [14hp](throughput/14hp-the-pipeline-sizes-itself-to-the-machine.md) | The pipeline sizes itself to the machine: lanes as processes (`embed-image` 46.8 -> 52.3 img/s, card 77% -> 88%; `clean` 47.4 -> 60.6 rows/s), `arrival`'s faiss capped at 4 threads (91.6 -> 122.2 rows/s, 6.2 cores -> 0.9), a per-stage VRAM fit test with florence2's batch read off the card (8.0 img/s beside a stranger's 4 GB, 6.5 beside 7 GB), a pool bounded by idle cores and GB, and `MemoryMax` derived at start; rates hold beside 6 GB of card or 12 busy loops (2026-10-09) |
| [14hq](throughput/14hq-the-taggers-missing-third-was-a-sort.md) | `caption-wd-tagger` 38.7 -> 57.4 img/s, card 66% -> 93% (forward alone 57.9): its pending select sorted all 4.59M rows per 2,048-row call (13.1s -> 56ms on an index keyed `(-pix_conf, id)`, revision 0016), the write sat on the card's thread (9.0s of 86.1s) and 8 images were decoded ahead of a batch of 32; the copy to the card todo/138 suspected is worth <= 1.2% (2026-10-09) |
| [14ii](throughput/14ii-suspects-was-most-of-the-vec-lane.md) | Entry 136: `suspects` held the vec lane **61.6%** of its busy time, 22.6 s/1k rows, 10x `reject`; a 100k-row burst through the gate's stages 86 -> 46 min with the untouched stages within 1.2 s/1k of themselves; its pending index was 184 MB over 860,457 rows nothing would stamp, dropped in revision 0020; `tiers`, `_iso` and the round loop deleted, `tier` kept as history; `emb_iso` is at 83.0% and its one consumer already refuses |
| [14ij](throughput/14ij-florence2-is-the-model-at-10-3-rows-a-second.md) | Entry 122: the tagger clears its 45 at 57.4 (§ 14hq); `caption-florence2` is **10.3 rows/s** over three cells (10.2-10.4) with the card at 94-95%, short of an 11 that assumed ~5s of picking a chunk where there was ~1.5s; 9.66 in the pipeline (p50 of 134 calls); 2.40M pending is 64.7 h |
| [14il](throughput/14il-fp8-is-37-percent-and-moves-siglip2s-vectors.md) | Entry 129 closed: FP8 (torchao, PerRow) on SigLIP2 is **97.3 img/s against bf16's 71.1 compiled (+37%)** and 0.62x eager, card 100% in every arm; it moves the stored vectors - p1 cos 0.9907, family top-1 **-0.0110 [-0.0173, -0.0050]** against fp16, the size of § 14eo's wrong resize - and block 0's `fc1` alone makes every vector NaN; bf16 itself costs -0.0060 [-0.0111, -0.0010], so the stored embedder stays fp16 |
| [14jb](throughput/14jb-speculative-decoding-is-slower-on-the-vision-path.md) | Entry 147 closed: a Qwen3-VL-2B draft on the 4B is **0.45x** (n-max 3) and 0.27x (n-max 8), accepting 7.2% / 2.7% of drafted tokens because it never sees the image; `ngram-mod` is 0.99x; `-md` alone silently drafts nothing on this build |
