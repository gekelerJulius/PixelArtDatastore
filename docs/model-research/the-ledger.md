# The ledger


### Live questions

- **`nvidia/Eagle2.5-8B`** — slot 4, **measured and it is a size flip**
  (§ 14cd). Pooled it ties the incumbent (subj@12 0.365 against `qwen3-vl`'s
  0.376, -0.011 [-0.079, +0.058], minimum detectable difference ±0.069), and
  the bands underneath both exclude zero: **+0.114 [+0.023, +0.205] below 32px
  (0.341 against 0.227, and florence2's 0.170)** and -0.119 [-0.208, -0.030]
  at or above. That is § 2d's condition on a fifth model, and below 32px is
  where `attrs.rank()` handed the answer to florence2 until both were retired (2026-10-16). **Both yardsticks
  are in (§ 14ch):** at 500 rows the split holds (+0.103 [+0.037, +0.168]
  below 32px, n=214), and in the merge it shrinks to **+0.037 [-0.005,
  +0.079]**, inside the ±0.042 that sample resolves. 113 img/min at 90% util,
  so the slice below 32px is 6.0h. What is left is packaging: its remote code
  is transformers-4.57 and runs only in `.venv-eagle` (§ 14cd lists the four
  breaks), so as a stage it is a second interpreter or a GGUF nobody has made,
  for at most +0.08 subject on 3.3% of the corpus. **Declined** (2026-09-11):
  an interval that does not clear zero buys neither the packaging nor the card.
  NSCLv1 was never the blocker, because the corpus is private.

### Measured on this corpus and ruled out (2026-09-10, § 14cd)

- **`ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF`** — slot 4/5, measured and lost
  twice (§ 14cd). IQ2_XS fits whole (11.3 GB with the mmproj at `-ngl 99 -c
  8192`) and is coherent, so this is not a quantisation casualty: it is
  -0.101 [-0.175, -0.026] subj@12 behind the 8B at captioning, 40.8 img/min
  against ~200, and **0.365 against 0.444** as a reconciler at a fifth of the
  rate. The size split favoured the smaller model again.
- **`XHToken/Spark-X2.5-4B`** — slot 5, measured and lost (§ 14cd). **Its
  block was already lifted**: `spark2_5` landed upstream 2026-09-06 and
  § 14cc's `build-new` carries it, so no rebuild was needed (one was done
  anyway, 40 minutes for nothing). Merge subj@12 0.259 against the incumbent's
  0.444 on the same 200 rows — 0.381 against 0.487 unbudgeted, so it is not
  the preamble alone. IFEval 93.0 did not survive contact with a schema over
  four disagreeing sources.
- **`nvidia/LocateAnything-3B`** — slot 7, measured and lost (§ 14cd), harder
  than SAM3 did: presence **AUC 0.5025**, and it separates 0.005 of the pairs
  because it returns a box for 100% of true prompts and 99.5% of false ones,
  mean area half the image. Against the cosine's 0.8966 on the same 200 rows.
  Third grounding instrument, same answer: localisation carries nothing on
  sprites, and this one cannot abstain either.
- **`tencent/WeMM-Embedding-2B`** — slot 1, measured and lost (§ 14cd). The
  cost prior in this file was wrong (1.55x so400m, not 5–7x, and that without
  its optional kernels); the score is what kills it: **-0.056 [-0.090, -0.024]
  cat@1 on pixelgpt** paired over items, and a tie on the 154-sprite asset set
  (-0.006 [-0.058, +0.045]). Concatenated it is § 2b's shape for the third
  time — +0.026 [-0.019, +0.071] on assets, -0.020 [-0.048, +0.008] on
  pixelgpt — so not a second pass either.

### Measured on this corpus and ruled out (2026-10-19, § 14jm)

- **`openbmb/MiniCPM-V-4.7-1B`** — slot 4, measured and lost. As a GGUF at
  production's `-np 6` it runs at 1.48x the 4B's rate, but it is -0.061
  [-0.101, -0.020] on the judged subject, the Qwen3-VL-2B's trade again. Its
  native video input was the GIF hope. On GIFs it ties the montage
  (+0.000 [-0.094, +0.094], n=96), and its motion sentences are
  boilerplate. Apache-2.0, transformers ≥ 5.18 (`.venv-mcpv`).
- **`openbmb/MiniCPM-V-4.7-35B-A3B`** (GGUF Q4_K_M) — slot 4, measured and
  lost. It fits the 4070 only with `--n-cpu-moe 24`, which gives 41 img/min
  at 50% card. On the judged subject it is -0.042 [-0.083, -0.004] against
  the 8B. Opus's +0.057 lexical "win" was generic nouns scoring.

### Read off the 2026-10-19 trending list and not measured

- **`LiquidAI/d1-3B`, `Cloudflare/clef-flash`**: decision models. They return
  a probability per schema option and no free text, so they could only serve
  slot 8, whose ceiling is the labels.
- **`openbmb/Trident-Qwen3VL-2B`, `ATH-MaaS/Ovis-Omni-Embedding-3B`**: slot 1
  VLM-embedders. WeMM-Embedding-2B is the prior against this class (§ 14cd),
  and a new embedder means a re-embed of the corpus. `facebook/meta-encoder`
  is 29.8B and gated.
- **`google/embeddinggemma-2`**: slot 3 has never been the bottleneck.
- **`pixai-labs/pixai-tagger-v1.0`**: an anime tagger. Slot 6 is now the
  noun head, which beat wd-tagger outright (§ 14jd).
- **`MCG-NJU/OneStreamer-4B`, `ZhuYuhan/VideoJev-4B`**: streaming-video QA
  and temporal grounding, not captioning.
- **Qwen3.8-Flash-Next, DeepSeek-V4.1-Flash, Nemotron-3.5 VL 74B/120B,
  Muse-Spark**: past one 4070. The 35B-A3B above shows what CPU-offloaded
  experts cost.
- **MOSS-Image, Qwen-Image-2.1-Turbo, flux-3-image-klein**: generators. They
  are consumers of this dataset, not stages (docs/generation.md).

### Ruled out, with the reason

- **`sentence-transformers/all-MiniLM-L6-v2`** — slot 3, strictly worse than
  the incumbent (384d vs 1024d, 256-wordpiece truncation), and text embedding
  has never been a bottleneck. **The uses proposed for it are real and need no
  new model**: `embed.run_texts()` embeds one string per image (the merged
  caption, else every captioner's concatenated) and titles/descriptions are
  never embedded at all. That is a second row source through the incumbent.
- **`openbmb/MiniCPM5-2B`** — text-only (`LlamaForCausalLM`, no vision tower),
  so it can only compete for slot 5, where the only pure-text work is `focus()`
  — already cheap because it asks once per distinct text. A second llama-swap
  entry also breaks the one-entry-three-stages arrangement.
- **`facebook/sam3`** — slot 7, measured and lost (§ 14p). Kept as a ≥128px
  feature, never a gate. **SAM3.1 remains unmeasured**: it ships only the
  original `.pt` and `convert_sam3_to_hf.py` maps *none* of it (1468 missing
  keys, silently, under `strict=False`) — the run that appeared to score it was
  scoring a randomly initialised model.
- **`facebook/dinov3-vitl16` / `dinov2-large`** — slot 1, measured and lost:
  0.168 and 0.128 cat@1 against SigLIP2's 0.188.
- **`ByteDance/Ouro-1.4B`** — research-only framing, pinned
  `transformers<4.56`, no GGUF so it cannot sit behind llama-swap. The pin is
  no longer a reason not to *measure* it (the sidecar recipe above is five
  minutes, § 14cd); it is still a reason it could not become a stage, and the
  licence is the older half of this rejection anyway.
- **`Qwen/Qwen-Image-Layered`** — object-hierarchy arm 4, measured and lost
  (§ 14ik). It fits the 4070 only as GGUF Q3_K_M with CPU offload: 528 s/img
  with the card at 98%, 43 years for 2.6M images. As a cut it matched 0 of 4
  of cards5's wrongs [0.000, 0.602] against a bar of 0.80, because it layers
  by scene depth, not by object. Its layers keep the native grid and repaint
  the colours (a median 33% of opaque pixels off the source palette, bar 2%),
  so it is not an augmentation source either.
- **`baidu/Unlimited-OCR`** — 3B/image for a capability no stage consumes.
- **`perplexity-ai/pplx-pii-masking`** (600M, MIT) — not a pipeline stage; it
  belongs to a corpus *release* checklist. Hours of CPU on the day that matters.

### Downstream, if video ever becomes a target

- **`MiniMax-H3`** (20B omni, restrictive community licence, GGUF via unsloth)
  — a *consumer* of this dataset, not a stage in it. A 20B denoiser wants the
  whole card, so it is a post-`attrs` question at the earliest.

---
