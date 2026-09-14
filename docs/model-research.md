# Models: the slots, the harness, and the ledger

Which models this pipeline could swap, what each slot's incumbent already
scores, the exact command that scores a challenger, and every model looked at
so far with the reason it is or is not live. Numbers measured on this corpus
live in [measured/](measured/README.md) and win over anything below; the August 2026
literature survey this file started as is the appendix at the bottom.

Keep it current the way [TODO.md](../TODO.md) is kept: a challenger that is
measured leaves the candidate list and becomes a row in its slot's table, with
the § it was measured in. A model nobody can name a slot for does not go in the
list at all — the first question is always which of the eight slots it is
competing for, because a model with no slot has no yardstick and cannot be
compared to anything.

## The slots

Eight places a model sits in this pipeline. The incumbent's number is what a
challenger has to beat, and the last column is where that number came from.

| # | Slot | Incumbent | Number to beat | Where |
|---|------|-----------|----------------|-------|
| 1 | Image embedder (`emb_image`) | `siglip2-so400m-patch14-384` | 0.188 cat@1 pixelgpt, 0.870 class@1 assets | `bench.py` header |
| 2 | Image embedder, fine-tuned | `emb_pixel_img` (LoRA on the same tower) | margin 40.0% → 26.7%, dup cosine 0.4505 → 0.8393 | § 14bi, § 14bg |
| 3 | Text embedder (`emb_text`) | `Qwen3-Embedding-0.6B`, 1024d | never been a bottleneck; it is also the *ruler* for slot 4 | `embed.TEXT_MODEL` |
| 4 | Captioner | qwen3-vl, then florence2 / joycaption by size (`attrs.rank`) | subj@12 0.396 on 500 `opus` rows; 0.257 below 32px, where Eagle2.5 reads 0.360 | § 14ch |
| 5 | Reconciler (`merged`) | qwen3-vl behind llama-swap | one call does not replace four stages: 12 points of subject worse, twice | § 14bv |
| 6 | Tagger | `wd-eva02-large-tagger-v3` | its own threshold defines the label, so score it on the non-circular subset only | CLAUDE.md |
| 7 | Tag verifier / grounding | whole-image cosine | **AUC 0.9348** on hand-written subjects, 0.6170 on wd's own tags; ensemble 0.8038 | § 14p, § 14z |
| 8 | Attribute probe | logistic regression over stored vectors | 0.72–0.75 on `outline` **whatever the backbone is** — this slot has a ceiling, not an incumbent | § 14ae |

### 1–2. Image embedder

```bash
pad bench embed siglip2,<challenger> --set ~/Projects/TheKnownWorld/assets
pad bench embed siglip2,<challenger>            # pixelgpt, 20k 24x24 sprites
```

A challenger is a new key in `embed.IMAGE_MODELS`, never an edit to the
`siglip2` repo string: that silently invalidates the corpus's stored vectors.
The new key gets its own `emb_<name>` table for free. Two standing results
shape the prior here: **DINOv3 and DINOv2 both lose to SigLIP2 on both eval
sets**, and **the fine-tune lever beats the base-model lever** — `emb_pixel_img`
won in-domain at no re-embed cost, so a challenger tower is only interesting if
fine-tuning *it* is on the table. Also price the swap, not just the score: a
corpus-wide re-embed is ~4.7h and five thresholds (`notpix`, `dupes`,
outliers, sheetness, `align.GATE`) are calibrated on the vectors it replaces.

`--freeze-image` fine-tunes are invisible to this bench: their vision weights
are bit-identical to `siglip2` and the bench scores the same vectors twice
(§ 14ax).

### 3. Text embedder

Changing `embed.TEXT_MODEL` re-scores every captioner ever benched, because
`pad bench caption --cosine` matches candidate captions against ground truth
through it. That is a reason for care, not for never doing it — but a swap
means re-running the caption table above it, so it is priced as a slot-4
change too.

### 4. Captioner

```bash
pad bench caption florence2,joycaption,<challenger> --set opus   # 866 hand-labelled subjects
pad bench caption ... --by-source                                # entry 0's yardstick
```

`--set opus` is the only set labelled in a captioner's own vocabulary. Two
things that have caught every previous challenger: **the ranking flips with
sprite size** (a small model reads a small sprite — hence `attrs.rank()` being
size-conditional, and hence "bigger model" not being an argument on a corpus
that is 38% opengameart sprites), and **the merge prompt is worth more than the
choice of second model** — the ensemble scored *below* its best member until it
was told to commit to a subject.

### 5. Reconciler

Schema-constrained reconcile, so IFEval-type instruction-following is the axis,
not coding or math. It shares one llama-swap entry with `caption` and
`artist-focus`, which is deliberate — it is what stops the card swapping every
time the scheduler alternates lanes. A challenger that needs its own entry is
paying a model swap per lane change, and that cost belongs in its estimate.

### 7. Tag verifier / grounding

```bash
pad verify agree,cosine,<challenger> -n 200 --set opus   # comparable with § 14p
pad verify --ensemble --set tags                          # the real population
```

The slot where the most money has been lost. SAM3 was supposed to beat a
whole-image cosine at "is the knight anywhere in these pixels" and did not:
presence 0.697, **mask area 0.557**, against the cosine's 0.9348 on the same
200 rows — and 0.812 above 128px against 0.650 below 32px is why. Localisation
carries nothing on sprites. Any grounding model arrives with that prior and
the same 200-row gate.

**LocateAnything-3B then scored 0.5025** on that gate (§ 14cd) — a box for
100% of true prompts and 99.5% of false ones — so the prior is now two
instruments deep and the next candidate needs a reason it will abstain, not a
better detector. A probe writes `probes/<name>probe.json` and
`verify.replay` reads it back, so ranking a fourth one costs no GPU.

### 8. Attribute probe

`pad probe <attr> --dry`. Four backbones gave 0.72–0.75 on `outline` — the
ceiling is the label, not the vectors, so a new encoder does not move this
slot and should not be justified by it.

## How a challenger is measured

In this order. Every step before the last is minutes, and each one has killed
something.

1. **Which slot, and what does it beat?** No slot, no yardstick, no entry.
2. **Can it load at all?** For GGUF, ask the build that actually serves:
   `git -C /home/juli/llama.cpp-head rev-list --count HEAD..origin/master`, and
   grep the arch string in its `src/` and `tools/mtmd/`. **`/home/juli/llama.cpp`
   is the retired build and answers this question wrong** — it is 299 behind
   because it was abandoned at § 14q, and the wrapper has pointed elsewhere
   since. **And grep `build-new/bin/libllama.so` before building anything**:
   § 14cc left a build at today's master, so the arch a candidate needs is
   usually already compiled — `Spark-X2.5-4B` cost 40 minutes of rebuild for a
   directory that already had `spark2_5` in it (§ 14cd). A rebuild is 40
   minutes and is not free either way: the last one was worth 1.26x (§ 14s),
   the one after it was **-2.7%** and was not adopted (§ 14cc).
   For transformers: a pinned `transformers<x` is a hard no **for the
   pipeline** — it cannot coexist with the rest of the venv — but it is not a
   reason to leave the model unmeasured. A sidecar is five minutes:
   `python -m venv .venv-eagle`, `uv pip install --python .venv-eagle/bin/python
   transformers==4.57.1`, then one `.pth` in its site-packages naming the main
   venv's, so torch and everything else is shared and only transformers is
   shadowed. `.venv-eagle/bin/python -m pad bench caption <name> --set opus`
   scores it through the same harness (§ 14cd). What the pin *does* decide is
   whether a winner can become a stage.
3. **Licence.** Research-only weights cap what the corpus can ever be. Record
   it in the ledger even when benching anyway.
4. **Cost per image, times the corpus** (689,529 live on 2026-09-14). 0.145
   s/image is 50 hours; 4.65 s/image is 66 days. A rate is not a measurement without `nvidia-smi` beside it — the
   caption server sat at 85 img/min and 45% utilisation for two weeks and was
   200 img/min for a flag change (§ 14f).
5. **The kill-gate, on a few hundred rows.** If the yardstick can be asked of
   400 rows it is not blocked on a column, a migration or a card slot
   (§ 14u, § 14v). 500 images is the standard draw and a CPU-only embedder
   bench of that size is 9 minutes on cores 8–19 with the pipeline still
   running (§ 14b):
   ```bash
   taskset -c 8-19 env PAD_DEVICE=cpu OMP_NUM_THREADS=12 .venv/bin/python -m pad bench embed <name>
   ```
6. **Only then a corpus pass**, under `./gpu-job.sh`, with the pipeline stopped.

Two rules that decide how the result is written down: **a tie needs a bound**
(a TOST or a minimum detectable effect, quoted as a fraction of what a *wrong*
answer costs on the same scale), and **a scorer derived from the incumbent's
own threshold separates the classes by construction** — quote the
non-circular subset or the number is measuring the label.

Both rules have a script now, so neither is a judgement call:

```bash
probes/capgate.py qwen3-vl <challenger> -n 200   # slot 4: paired d, its 95%
                                                 # CI, the MDE at that n, and
                                                 # the split at 32px native
probes/embgate.py siglip2 <challenger> --set ~/Projects/TheKnownWorld/assets
```

`capgate` is what turned Eagle2.5's "ties the incumbent" into "+0.114 below
32px, -0.119 above it" (§ 14cd) — **run it before writing a tie down**, because
a pooled score on a corpus with a size condition is an average over two
different answers. `pad bench` itself now prints the rate and the card's
utilisation beside every score, so step 4 needs no separate run.

## The ledger

### Live questions

- **`nvidia/Eagle2.5-8B`** — slot 4, **measured and it is a size flip**
  (§ 14cd). Pooled it ties the incumbent (subj@12 0.365 against `qwen3-vl`'s
  0.376, -0.011 [-0.079, +0.058], minimum detectable difference ±0.069), and
  the bands underneath both exclude zero: **+0.114 [+0.023, +0.205] below 32px
  (0.341 against 0.227, and florence2's 0.170)** and -0.119 [-0.208, -0.030]
  at or above. That is § 2d's condition on a fifth model, and below 32px is
  where `attrs.rank()` still hands the answer to florence2. **Both yardsticks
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
- **`baidu/Unlimited-OCR`** — 3B/image for a capability no stage consumes.
- **`perplexity-ai/pplx-pii-masking`** (600M, MIT) — not a pipeline stage; it
  belongs to a corpus *release* checklist. Hours of CPU on the day that matters.

### Downstream, if video ever becomes a target

- **`MiniMax-H3`** (20B omni, restrictive community licence, GGUF via unsloth)
  — a *consumer* of this dataset, not a stage in it. A 20B denoiser wants the
  whole card, so it is a post-`attrs` question at the earliest.

---

## Appendix — the outside survey (August 2026)

> Written before any of this was measured here. Two of its headline
> recommendations did not survive contact with the corpus: DINOv3 loses to
> SigLIP2 on both eval sets, and the big art-domain captioners lose to the
> 0.77B generalist on pixel art. Kept because the reasoning is still the best
> map of the field, and because it records what was already looked at.

### TL;DR
- **Embedding:** Run a dual (ideally triple) stack — **DINOv2/DINOv3 ViT-L/16** (vision-only; best for style/texture/near-duplicate similarity of art) plus **SigLIP 2** (best open text-aligned model for search-by-phrase and zero-shot). Both fit easily in 12GB fp16. For anime/illustration specifically, add **WD EVA02-Large Tagger v3** (315M), whose penultimate features double as domain embeddings.
- **Captioning:** **JoyCaption Beta One** (SigLIP2 + Llama 3.1 8B; ~17GB bf16 but NF4/GGUF quants fit 6–12GB) is the best art/anime/pixel-friendly dataset captioner; **ToriiGate 0.5 / v0.4** (Qwen2-VL based) and **Qwen3-VL-4B/8B** are the strongest fallbacks that fit natively at 4-bit/8-bit.
- **The 16×16 problem:** No large pretrained encoder natively "sees" 16×16; you MUST upscale. Use **nearest-neighbor by an exact integer multiple of the patch size** (e.g., 16×16 → 256×256 at 16× for a patch-16 model) to preserve hard pixel edges. For a pure-sprite dataset, a small custom CNN/VQ-VAE trained directly on 16×16 (e.g., Pixel VQ-VAE) will beat any resized foundation model.

### Key Findings

#### Embeddings
1. **SigLIP 2** (Google DeepMind, February 2025; multilingual across 109 languages, combining sigmoid loss, decoder-based LocCa pretraining, and self-distillation with masked prediction) is the open-weights SOTA text-aligned encoder. Sizes: ViT-B (86M), L (303M), So400m (400M), g (1B). Critically it ships a **NaFlex** variant that preserves native aspect ratio and supports variable resolution/sequence length — the single most relevant "any-resolution" feature for mixed art sizes/aspect ratios. All variants fit in 12GB fp16.
2. **DINOv2 / DINOv3** (self-supervised, vision-only) are the community consensus best for **style/texture/visual-duplicate** retrieval, because their features are dominated by visual structure rather than text-semantics. DINOv3 (August 2025) spans ViT-S (21M) → ViT-7B (6.7B), all patch-16. DINOv2 is Apache-2.0; DINOv3 uses a custom (commercial-permitted but non-standard) license.
3. **Perception Encoder (Meta, NeurIPS 2025 oral)** and **MetaCLIP 2**, **EVA-02-CLIP**, **OpenCLIP ViT-H/bigG**, **JinaCLIP v2**, **Nomic Embed Vision**, **AIMv2** are all viable CLIP-family alternatives. EVA-02-CLIP-L scores strongly on zero-shot retrieval.
4. **VLM-based universal embeddings** (VLM2Vec-V2, GME, E5-V, and the new **Qwen3-VL-Embedding**) top the MMEB/MMEB-V2 leaderboards and inherit Qwen's naive dynamic resolution, but they are 2–8B params and heavier.
5. For **art style similarity specifically**, **CSD (Contrastive Style Descriptors)** from "Measuring Style Similarity in Diffusion Models" is the standard 768-d style descriptor; newer work (StyleDecoupler, CSD+) improves generalization and diagnoses failure cases.

#### Captioning
6. **JoyCaption Beta One** is purpose-built for uncensored, detailed dataset captioning across digital art, anime, and photoreal, with tag/booru modes. **ToriiGate** (v0.4 2B/7B, 0.5) is anime/illustration-specialized. **Qwen3-VL** (2B/4B/8B dense) is the best general open VLM that fits 12GB.
7. Photo-biased models (Llama 3.2 Vision, many LLaVA finetunes) tend to hallucinate on stylized/pixel art; anime-domain models and JoyCaption handle non-photographic content far better.

#### The 16×16 Pixel Art Problem
8. Every mainstream vision encoder resizes to a fixed grid (224/336/384/448) and most use bicubic/bilinear resampling that **blurs pixel art**. Qwen2.5-VL's smart_resize enforces a MIN_PIXELS floor (~56×56), so a 16×16 sprite is upscaled anyway — and by default not with nearest-neighbor.
9. Best-practice preprocessing: upscale with **nearest-neighbor** at an **integer multiple** to preserve hard edges.
10. **Pixel VQ-VAE** (2022) and **GameTileNet** (2025) show that either a purpose-built small model or CLIP-embeddings-with-upscaling are the two practical routes for sprite/tile datasets.

### Details

#### 1. Image Embedding Models

**SigLIP 2** — HF: `google/siglip2-so400m-patch14-384`, `google/siglip2-so400m-patch16-512`, and the NaFlex variants `google/siglip2-*-naflex`. Per the SigLIP 2 paper (Tschannen et al., arXiv:2502.14786), NaFlex "preprocesses the data by first resizing the input image such that the height and width after resizing are multiples of the patch size, while 1) keeping the aspect ratio distortion as small as possible and 2) producing a sequence length of at most the desired target sequence length"; NaFlex samples sequence lengths from {128, 256, 576, 784, 1024}. This is ideal for the wildly varying aspect ratios of an art/sprite dataset. ViT-L (303M) or So400m (400M) run comfortably in a couple GB of VRAM in fp16. Use via `transformers` (`Siglip2Model`) or `open_clip`. Best when queries may arrive as **text** (search-by-phrase, zero-shot tagging).

**DINOv2 / DINOv3** — HF: `facebook/dinov2-large` (300M), `facebook/dinov3-vitl16-pretrain-lvd1689m` (300M), `facebook/dinov3-vitb16-pretrain-lvd1689m` (86M), up to `facebook/dinov3-vit7b16-pretrain-lvd1689m` (6.7B). DINOv2 achieves 93% on Food-101 linear-probe vs CLIP 88%, and dramatically higher on fine-grained classes (70% vs 15% for CLIP on 10k species), with tighter intra-class clustering (V-measure 0.908 vs CLIP 0.719 on iNaturalist) — exactly the profile you want for **style clustering, dedup, and near-duplicate/instance retrieval** over an art dataset. Per the DINOv3 paper (arXiv:2508.10104), "DINOv3 attains the highest accuracy on the difficult iNaturalist21 dataset at 89.8%, outperforming even the best weakly-supervised model PEcore with 87.0%." DINOv3 is patch-16 (so it plays nicely with the 16× integer-upscale trick), accepts any image whose dimensions are multiples of 16, and otherwise crops to the nearest multiple. **Licensing:** DINOv2 Apache-2.0 (clean); DINOv3 custom license (commercial OK but requires "Built with DINOv3" attribution and legal review).

**Rule of thumb from the field:** CLIP-family (SigLIP 2) if any query will ever be words; DINO-family if queries are always images and you care about precise visual similarity. Run both and pick per-task on your own data slice.

**MIEB (Massive Image Embedding Benchmark, ICCV 2025):** Per Xiao et al. (ICCV 2025, pp. 22187–22198): "MIEB spans 38 languages across 130 individual tasks, which we group into 8 high-level categories. We benchmark 50 models across our benchmark, finding that no single method dominates across all task categories." Vision-encoder MIEB performance correlates with downstream MLLM performance. As of mid-2026 secondary reporting, **SigLIP 2 leads the open-weights field** on multimodal-MTEB-style evaluations (Cohere Embed v4 leads overall but is **API-only**, not local).

**VLM-based embeddings & MMEB-V2:** Per the Qwen3-VL-Embedding technical report (Li et al., arXiv:2601.04720), "Qwen3-VL-Embedding-8B attains an overall score of 77.8 on MMEB-V2, ranking first among all models" (as of January 2026), with a Retrieval score of ~81.1 — well above GME-7B (57.7 overall) and VLM2Vec-7B. These are heavier (2–8B) and inherit Qwen's dynamic resolution. **ColPali/ColQwen** provide late-interaction multi-vector embeddings for **visual document** retrieval — overkill for individual sprites but relevant if you index sprite sheets as pages.

**Anime/illustration-domain encoders:** The **WD v3 taggers** (SmilingWolf) come as SwinV2, ConvNeXt, ViT, ViT-Large, and **EVA02-Large** (`SmilingWolf/wd-eva02-large-tagger-v3`, 315M, trained on Danbooru through 2024-02-28). They output Danbooru-style tags but the **penultimate-layer features work as illustration-domain embeddings** — there's even a fork (`PrometheusProject/wd14_tagger_with_embeddings`) that exposes the embedding as a second ONNX output. **Camie Tagger** (7M+ anime images, 70k+ tags) is a newer SOTA anime tagger used in research for character analysis. JoyTag and DeepDanbooru are older alternatives. For anime/illustration similarity, these domain-trained features typically beat generic CLIP.

**Art style similarity:** **CSD** (Somepalli et al., "Measuring Style Similarity in Diffusion Models," arXiv:2404.01292) trains style descriptors via supervised contrastive learning on ~500k curated LAION artist images; cosine similarity of the 768-d output is the de-facto style-fidelity metric. Caveats from 2026 follow-ups: "When Style Similarity Scores Fail" (arXiv:2605.09030) shows raw CSD cosine can give negative discrimination gaps for some artists and recommends a CSLS + positional-interpolation-to-336 readout ("CSD+"); StyleDecoupler (arXiv:2601.17697) reports that unimodal DINOv2 features are "dominated by content" (28.63% WikiArt clustering ACC vs CLIP's 36.09%), so for *pure style* clustering a dedicated style model beats raw DINOv2.

**API-only (flag, NOT local):** Cohere Embed v4 (current multimodal-MTEB leader), Voyage multimodal, and Gemini/OpenAI embedding endpoints.

#### 2. Captioning / VLM Models

**JoyCaption Beta One** — HF: `fancyfeast/llama-joycaption-beta-one-hf-llava`; GitHub: `fpgaminer/joycaption`. Architecture: **SigLIP2 `google/siglip2-so400m-patch14-384` vision encoder + Llama 3.1 8B Instruct**, LLaVA-style, bf16. The official README states it "requires about 17GB of VRAM in its native bfloat16 precision, and runs comfortably on 24GB and up GPUs," while the GUI README sets the requirement at "minimum 24GB VRAM at bf16 precision (8GB in nf4 quantization mode)." To fit a 12GB 4070: use **NF4 4-bit** (`John6666/llama-joycaption-beta-one-hf-llava-nf4`, ~6–8GB, tested to 6GB cards) or **GGUF** via llama.cpp/ComfyUI (`mradermacher/...GGUF`: Q4_K_M ~4.9GB, Q6_K ~6.6GB LLM component + a separate mmproj vision file; `concedo/llama-joycaption-beta-one-hf-llava-mmproj-gguf`). It has explicit modes for Descriptive, Straightforward, Stable Diffusion prompt, MidJourney, **Danbooru/booru tags**, and Art Critic — designed for LoRA/diffusion dataset captioning and explicitly covers digital art, anime, and furry. Best choice for your use case. Fastest batch inference via vLLM (`vllm serve fancyfeast/llama-joycaption-beta-one-hf-llava --max-model-len 4096 --enable-prefix-caching`), though vLLM is memory-hungry — on 12GB prefer the GGUF/NF4 path. Note: Beta One is a captioner, not a general instruction-follower.

**ToriiGate** — HF: `Minthy/ToriiGate-v0.4-7B` and `-2B` (Qwen2-VL based, finetuned on 900k+ artwork-caption pairs), plus the newer `Minthy/ToriiGate-0.5` with character knowledge current to Dec 2025 and a GGUF release (`SleepVeryHard/ToriiGate-0.5_GGUF`). Note v0.3 was Idefics3-8B-Llama3 based. Specialized for anime/digital-illustration captioning, structured JSON/markdown output, bounding boxes, and character names (the only small open VLM at release that handled multiple character names well); uncensored. The 2B fits natively in 12GB; the 7B fits at 4–8bpw quant. Excellent secondary/anime-focused captioner, and it accepts booru tag hints to steer output.

**Qwen3-VL** (Qwen Team; dense 2B/4B/8B/32B + MoE 30B-A3B/235B-A22B) — HF: `Qwen/Qwen3-VL-8B-Instruct`, `-4B-Instruct`, `-2B-Instruct` (Instruct and Thinking variants). Released October 2025 (technical report arXiv:2511.21631); GGUF supported in llama.cpp since Oct 30, 2025; official GGUF/FP8 on HF; runs via Ollama (`ollama pull qwen3-vl:8b`). **On 12GB: run the 8B at 4-bit or the 4B at 8-bit.** Key feature: Qwen's **naive dynamic resolution** processes native aspect ratios with a 256K context. The 2B is ~1.9GB and runs on 4GB cards. Qwen2.5-VL 3B/7B remain solid fallbacks.

**Other 12GB-viable VLMs:** InternVL3.5-4B/8B (QLoRA finetune fits ~8.2GB; strong dynamic resolution + multi-image), MiniCPM-V 4.5/4.6 (~6GB, aggressive 4x/16x token compression — very efficient), Gemma 3 4B (SigLIP encoder, ~3–4GB) and 12B (at quant), Ovis2.5, Phi-4-multimodal, GLM-4.1V/4.5V, Kimi-VL, Idefics3, Florence-2 (tiny, fast, but weaker on stylized art), Moondream 2/3 (<4GB), SmolVLM2. Llama 3.2 Vision 11B fits at quant but is **photo-biased** and weaker on stylized/pixel art.

**Tooling:** `taggui` and ComfyUI captioning nodes (e.g., `1038lab/ComfyUI-JoyCaption`, `MNeMoNiCuZ/ToriiGate-batch`) for batch dataset captioning; `wdv3-timm` / `wdv3-jax` / `nawka12/wdv3-timm-bulk` for WD taggers; `transformers` 4-bit (bitsandbytes NF4), `vLLM` (AWQ/FP8), `llama.cpp`/Ollama/LM Studio (GGUF) for inference; `sentence-transformers`, `open_clip`, `timm` for embeddings.

#### 3. The 16×16 Pixel Art Problem

**Why it's hard:** All mainstream encoders resize to a fixed grid — CLIP 224, SigLIP 384/512, most VLMs to a patch-multiple — and default resampling is bicubic/bilinear, which **anti-aliases and destroys hard pixel edges**. Even "any-resolution" models have a floor: Qwen2.5-VL's `smart_resize` uses `MIN_PIXELS = 4*28*28 = 3136` (~56×56) and `IMAGE_FACTOR = 28` (patch 14 × 2×2 merge), so a 16×16 sprite is **upscaled to ~56×56 regardless**, using non-nearest resampling by default. Qwen3-VL uses factor 32. You can override via `min_pixels`/`max_pixels` or `resized_height`/`resized_width` in the processor, but you cannot make the base ViT natively 16×16.

**Best-practice preprocessing (do this yourself before the model):**
- **Nearest-neighbor** upscaling is unambiguously correct for pixel art; bilinear/bicubic blur it (universal consensus across pixel-art tooling — they "average each new pixel against the ones around it, which is right for photographs and wrong for art where the hard edge is the drawing").
- **Integer-multiple** scaling avoids uneven pixel staggering (a 3.5× scale gives some source pixels four output pixels and neighbors three, putting a visible stagger through straight lines).
- **Patch-alignment trick (inferred, not a documented named method):** upscale a 16×16 sprite by an exact multiple of the model's patch size — e.g., **16×16 → 256×256 at 16× for a patch-16 model** (DINOv3, WD-EVA02), or **16×16 → 224×224 at 14× for a patch-14 model** — so each art pixel maps onto a clean block of the patch grid. The arithmetic is coherent (patch-14 ViT at 224 = 14×14 patches; patch-16 at 256 = 16×16 patches) and every building block (nearest-neighbor > bicubic; integer scaling; ViT patch math) is well-sourced, but I found **no citable community source empirically validating the specific combined trick** — treat it as a reasoned recommendation to A/B test, not established practice. Note SigLIP2-so400m is 384px, which is not an exact multiple of 14 (384/14 ≈ 27.4), a subtlety when aligning — patch-16 backbones give cleaner alignment.
- Because DINOv3 and WD-EVA02 are patch-16, upscaling 16×16 by 16× → 256×256 aligns perfectly to a 16×16 patch grid — a clean pairing worth testing first.

**Pixel-art-specific research/models:**
- **Pixel VQ-VAE** (arXiv:2203.12130) — a VQ-VAE tailored to pixel art, evaluated on Pokémon sprites, producing better embeddings for downstream sprite tasks than generic autoencoders. Evidence that **training small directly on sprites beats resizing into a large pretrained model** when your domain is pure pixel art.
- **GameTileNet** (arXiv:2507.02941) — a semantic dataset for low-resolution game art; its pipeline splits tilesets into 32×32 units, **upscales tiles, then embeds with CLIP + a multi-label MLP** for affordance/object labeling. A concrete blueprint for a sprite tagging/retrieval pipeline, and direct confirmation that "upscale then CLIP" is the practical community route for low-res tiles.
- **The Five-Dollar Model** (arXiv:2308.04052) and various sprite-GAN/autoencoder projects train directly on 16×16–32×32 one-hot/RGBA sprites.
- **Custom-from-scratch verdict:** For a homogeneous 16×16 sprite corpus, a small CNN or VQ-VAE trained natively on 16×16 will capture pixel-exact features that any 224px-resized foundation model loses. For a heterogeneous art dataset (mixed pixel art + hi-res illustration), the pretrained-encoder-plus-nearest-neighbor-upscale route is more practical and reusable.

### Recommendations

**Recommended stack (staged):**

1. **Start here (embeddings):**
   - Style/dedup/visual similarity: **DINOv2 ViT-L/14** (`facebook/dinov2-large`, Apache-2.0) or **DINOv3 ViT-L/16** (`facebook/dinov3-vitl16-pretrain-lvd1689m`) if the license is acceptable. Feed art at native/upscaled resolution (a multiple of the patch size).
   - Text-searchable retrieval: **SigLIP 2 So400m NaFlex** (`google/siglip2-so400m-patch16-naflex`) for aspect-ratio-preserving search-by-phrase.
   - Anime/illustration domain: **WD EVA02-Large Tagger v3** (`SmilingWolf/wd-eva02-large-tagger-v3`) penultimate features + its tags.
   - Store all three vector sets; route queries by type. This directly answers MIEB's "no single model wins" finding.

2. **Captioning:**
   - Primary: **JoyCaption Beta One** at NF4 or GGUF Q5/Q6 (fits 12GB), booru-tag + descriptive modes for dataset labeling.
   - Anime-heavy content: **ToriiGate v0.4-7B** (4-bit) or **0.5 GGUF**.
   - General fallback / speed: **Qwen3-VL-8B** (4-bit) or **-4B** (8-bit), using dynamic resolution.

3. **For 16×16 sprites specifically:**
   - Preprocess every sprite with **nearest-neighbor integer upscale to the patch grid** (16×→256 for patch-16; 16×→224 for patch-14). A/B test nearest vs bicubic on a labeled slice.
   - If the corpus is pure sprites and large, **train a Pixel-VQ-VAE / small CNN on native 16×16** for embeddings; use it alongside the upscale-CLIP route.
   - For captioning tiny sprites, upscale first, then feed to JoyCaption/Qwen3-VL — and explicitly set Qwen's `min_pixels`/`resized_height`/`resized_width` so you control the resize rather than the default bicubic floor.

**Benchmarks/thresholds that change the plan:**
- If style-clustering purity (silhouette / NMI) from DINO is poor on your art, add **CSD** (with the CSLS/pos-interp-336 "CSD+" readout) as a dedicated style vector.
- If captioning throughput is too low at bf16, drop to 4-bit — accept a small quality hit; if quality drops too far on art, move from Qwen3-VL to JoyCaption.
- If nearest-neighbor upscale still yields blurry/incorrect captions on 16×16, that's the signal to commit to a from-scratch sprite model.

### Caveats
- **License flags:** DINOv3 (custom license — attribution + legal review); JoyCaption/ToriiGate are permissive/open but produce uncensored output; Llama 3.2 Vision under the Llama license; Qwen models Apache-2.0 (check per-repo); WD taggers permissive. DINOv2 was relicensed from CC-BY-NC to Apache-2.0.
- **API-only, not local:** Cohere Embed v4 (current multimodal-MTEB leader), Voyage multimodal, Gemini/OpenAI embeddings.
- **VRAM figures are approximate** and depend on context length, batch size, image resolution (visual tokens scale with pixels), and flash-attention. Higher input resolution rapidly increases VLM VRAM — a real concern if you upscale sprites to 256/448 before a VLM.
- **The patch-alignment trick for tiny sprites is an informed inference**, not a documented, benchmarked technique — validate on your own data before relying on it. Nearest-neighbor and integer scaling individually are well-established.
- **No single embedding model wins all tasks** (MIEB's central finding) — the dual/triple-vector approach is deliberate.
- Some cited VRAM/benchmark numbers come from vendor blogs and community guides (Unsloth, Ollama, Codersera, Eden AI) rather than peer-reviewed sources; treat throughput/VRAM claims as indicative and benchmark on your own hardware.
