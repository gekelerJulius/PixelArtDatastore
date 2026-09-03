# Local Image Embedding & Captioning Models for Pixel Art on a 12GB RTX 4070 (August 2026)

> Survey of the outside literature (August 2026).
> Numbers measured on this corpus are in [measured.md](measured.md)
> and win where they disagree.

## TL;DR
- **Embedding:** Run a dual (ideally triple) stack — **DINOv2/DINOv3 ViT-L/16** (vision-only; best for style/texture/near-duplicate similarity of art) plus **SigLIP 2** (best open text-aligned model for search-by-phrase and zero-shot). Both fit easily in 12GB fp16. For anime/illustration specifically, add **WD EVA02-Large Tagger v3** (315M), whose penultimate features double as domain embeddings.
- **Captioning:** **JoyCaption Beta One** (SigLIP2 + Llama 3.1 8B; ~17GB bf16 but NF4/GGUF quants fit 6–12GB) is the best art/anime/pixel-friendly dataset captioner; **ToriiGate 0.5 / v0.4** (Qwen2-VL based) and **Qwen3-VL-4B/8B** are the strongest fallbacks that fit natively at 4-bit/8-bit.
- **The 16×16 problem:** No large pretrained encoder natively "sees" 16×16; you MUST upscale. Use **nearest-neighbor by an exact integer multiple of the patch size** (e.g., 16×16 → 256×256 at 16× for a patch-16 model) to preserve hard pixel edges. For a pure-sprite dataset, a small custom CNN/VQ-VAE trained directly on 16×16 (e.g., Pixel VQ-VAE) will beat any resized foundation model.

## Key Findings

### Embeddings
1. **SigLIP 2** (Google DeepMind, February 2025; multilingual across 109 languages, combining sigmoid loss, decoder-based LocCa pretraining, and self-distillation with masked prediction) is the open-weights SOTA text-aligned encoder. Sizes: ViT-B (86M), L (303M), So400m (400M), g (1B). Critically it ships a **NaFlex** variant that preserves native aspect ratio and supports variable resolution/sequence length — the single most relevant "any-resolution" feature for mixed art sizes/aspect ratios. All variants fit in 12GB fp16.
2. **DINOv2 / DINOv3** (self-supervised, vision-only) are the community consensus best for **style/texture/visual-duplicate** retrieval, because their features are dominated by visual structure rather than text-semantics. DINOv3 (August 2025) spans ViT-S (21M) → ViT-7B (6.7B), all patch-16. DINOv2 is Apache-2.0; DINOv3 uses a custom (commercial-permitted but non-standard) license.
3. **Perception Encoder (Meta, NeurIPS 2025 oral)** and **MetaCLIP 2**, **EVA-02-CLIP**, **OpenCLIP ViT-H/bigG**, **JinaCLIP v2**, **Nomic Embed Vision**, **AIMv2** are all viable CLIP-family alternatives. EVA-02-CLIP-L scores strongly on zero-shot retrieval.
4. **VLM-based universal embeddings** (VLM2Vec-V2, GME, E5-V, and the new **Qwen3-VL-Embedding**) top the MMEB/MMEB-V2 leaderboards and inherit Qwen's naive dynamic resolution, but they are 2–8B params and heavier.
5. For **art style similarity specifically**, **CSD (Contrastive Style Descriptors)** from "Measuring Style Similarity in Diffusion Models" is the standard 768-d style descriptor; newer work (StyleDecoupler, CSD+) improves generalization and diagnoses failure cases.

### Captioning
6. **JoyCaption Beta One** is purpose-built for uncensored, detailed dataset captioning across digital art, anime, and photoreal, with tag/booru modes. **ToriiGate** (v0.4 2B/7B, 0.5) is anime/illustration-specialized. **Qwen3-VL** (2B/4B/8B dense) is the best general open VLM that fits 12GB.
7. Photo-biased models (Llama 3.2 Vision, many LLaVA finetunes) tend to hallucinate on stylized/pixel art; anime-domain models and JoyCaption handle non-photographic content far better.

### The 16×16 Pixel Art Problem
8. Every mainstream vision encoder resizes to a fixed grid (224/336/384/448) and most use bicubic/bilinear resampling that **blurs pixel art**. Qwen2.5-VL's smart_resize enforces a MIN_PIXELS floor (~56×56), so a 16×16 sprite is upscaled anyway — and by default not with nearest-neighbor.
9. Best-practice preprocessing: upscale with **nearest-neighbor** at an **integer multiple** to preserve hard edges.
10. **Pixel VQ-VAE** (2022) and **GameTileNet** (2025) show that either a purpose-built small model or CLIP-embeddings-with-upscaling are the two practical routes for sprite/tile datasets.

## Details

### 1. Image Embedding Models

**SigLIP 2** — HF: `google/siglip2-so400m-patch14-384`, `google/siglip2-so400m-patch16-512`, and the NaFlex variants `google/siglip2-*-naflex`. Per the SigLIP 2 paper (Tschannen et al., arXiv:2502.14786), NaFlex "preprocesses the data by first resizing the input image such that the height and width after resizing are multiples of the patch size, while 1) keeping the aspect ratio distortion as small as possible and 2) producing a sequence length of at most the desired target sequence length"; NaFlex samples sequence lengths from {128, 256, 576, 784, 1024}. This is ideal for the wildly varying aspect ratios of an art/sprite dataset. ViT-L (303M) or So400m (400M) run comfortably in a couple GB of VRAM in fp16. Use via `transformers` (`Siglip2Model`) or `open_clip`. Best when queries may arrive as **text** (search-by-phrase, zero-shot tagging).

**DINOv2 / DINOv3** — HF: `facebook/dinov2-large` (300M), `facebook/dinov3-vitl16-pretrain-lvd1689m` (300M), `facebook/dinov3-vitb16-pretrain-lvd1689m` (86M), up to `facebook/dinov3-vit7b16-pretrain-lvd1689m` (6.7B). DINOv2 achieves 93% on Food-101 linear-probe vs CLIP 88%, and dramatically higher on fine-grained classes (70% vs 15% for CLIP on 10k species), with tighter intra-class clustering (V-measure 0.908 vs CLIP 0.719 on iNaturalist) — exactly the profile you want for **style clustering, dedup, and near-duplicate/instance retrieval** over an art dataset. Per the DINOv3 paper (arXiv:2508.10104), "DINOv3 attains the highest accuracy on the difficult iNaturalist21 dataset at 89.8%, outperforming even the best weakly-supervised model PEcore with 87.0%." DINOv3 is patch-16 (so it plays nicely with the 16× integer-upscale trick), accepts any image whose dimensions are multiples of 16, and otherwise crops to the nearest multiple. **Licensing:** DINOv2 Apache-2.0 (clean); DINOv3 custom license (commercial OK but requires "Built with DINOv3" attribution and legal review).

**Rule of thumb from the field:** CLIP-family (SigLIP 2) if any query will ever be words; DINO-family if queries are always images and you care about precise visual similarity. Run both and pick per-task on your own data slice.

**MIEB (Massive Image Embedding Benchmark, ICCV 2025):** Per Xiao et al. (ICCV 2025, pp. 22187–22198): "MIEB spans 38 languages across 130 individual tasks, which we group into 8 high-level categories. We benchmark 50 models across our benchmark, finding that no single method dominates across all task categories." Vision-encoder MIEB performance correlates with downstream MLLM performance. As of mid-2026 secondary reporting, **SigLIP 2 leads the open-weights field** on multimodal-MTEB-style evaluations (Cohere Embed v4 leads overall but is **API-only**, not local).

**VLM-based embeddings & MMEB-V2:** Per the Qwen3-VL-Embedding technical report (Li et al., arXiv:2601.04720), "Qwen3-VL-Embedding-8B attains an overall score of 77.8 on MMEB-V2, ranking first among all models" (as of January 2026), with a Retrieval score of ~81.1 — well above GME-7B (57.7 overall) and VLM2Vec-7B. These are heavier (2–8B) and inherit Qwen's dynamic resolution. **ColPali/ColQwen** provide late-interaction multi-vector embeddings for **visual document** retrieval — overkill for individual sprites but relevant if you index sprite sheets as pages.

**Anime/illustration-domain encoders:** The **WD v3 taggers** (SmilingWolf) come as SwinV2, ConvNeXt, ViT, ViT-Large, and **EVA02-Large** (`SmilingWolf/wd-eva02-large-tagger-v3`, 315M, trained on Danbooru through 2024-02-28). They output Danbooru-style tags but the **penultimate-layer features work as illustration-domain embeddings** — there's even a fork (`PrometheusProject/wd14_tagger_with_embeddings`) that exposes the embedding as a second ONNX output. **Camie Tagger** (7M+ anime images, 70k+ tags) is a newer SOTA anime tagger used in research for character analysis. JoyTag and DeepDanbooru are older alternatives. For anime/illustration similarity, these domain-trained features typically beat generic CLIP.

**Art style similarity:** **CSD** (Somepalli et al., "Measuring Style Similarity in Diffusion Models," arXiv:2404.01292) trains style descriptors via supervised contrastive learning on ~500k curated LAION artist images; cosine similarity of the 768-d output is the de-facto style-fidelity metric. Caveats from 2026 follow-ups: "When Style Similarity Scores Fail" (arXiv:2605.09030) shows raw CSD cosine can give negative discrimination gaps for some artists and recommends a CSLS + positional-interpolation-to-336 readout ("CSD+"); StyleDecoupler (arXiv:2601.17697) reports that unimodal DINOv2 features are "dominated by content" (28.63% WikiArt clustering ACC vs CLIP's 36.09%), so for *pure style* clustering a dedicated style model beats raw DINOv2.

**API-only (flag, NOT local):** Cohere Embed v4 (current multimodal-MTEB leader), Voyage multimodal, and Gemini/OpenAI embedding endpoints.

### 2. Captioning / VLM Models

**JoyCaption Beta One** — HF: `fancyfeast/llama-joycaption-beta-one-hf-llava`; GitHub: `fpgaminer/joycaption`. Architecture: **SigLIP2 `google/siglip2-so400m-patch14-384` vision encoder + Llama 3.1 8B Instruct**, LLaVA-style, bf16. The official README states it "requires about 17GB of VRAM in its native bfloat16 precision, and runs comfortably on 24GB and up GPUs," while the GUI README sets the requirement at "minimum 24GB VRAM at bf16 precision (8GB in nf4 quantization mode)." To fit a 12GB 4070: use **NF4 4-bit** (`John6666/llama-joycaption-beta-one-hf-llava-nf4`, ~6–8GB, tested to 6GB cards) or **GGUF** via llama.cpp/ComfyUI (`mradermacher/...GGUF`: Q4_K_M ~4.9GB, Q6_K ~6.6GB LLM component + a separate mmproj vision file; `concedo/llama-joycaption-beta-one-hf-llava-mmproj-gguf`). It has explicit modes for Descriptive, Straightforward, Stable Diffusion prompt, MidJourney, **Danbooru/booru tags**, and Art Critic — designed for LoRA/diffusion dataset captioning and explicitly covers digital art, anime, and furry. Best choice for your use case. Fastest batch inference via vLLM (`vllm serve fancyfeast/llama-joycaption-beta-one-hf-llava --max-model-len 4096 --enable-prefix-caching`), though vLLM is memory-hungry — on 12GB prefer the GGUF/NF4 path. Note: Beta One is a captioner, not a general instruction-follower.

**ToriiGate** — HF: `Minthy/ToriiGate-v0.4-7B` and `-2B` (Qwen2-VL based, finetuned on 900k+ artwork-caption pairs), plus the newer `Minthy/ToriiGate-0.5` with character knowledge current to Dec 2025 and a GGUF release (`SleepVeryHard/ToriiGate-0.5_GGUF`). Note v0.3 was Idefics3-8B-Llama3 based. Specialized for anime/digital-illustration captioning, structured JSON/markdown output, bounding boxes, and character names (the only small open VLM at release that handled multiple character names well); uncensored. The 2B fits natively in 12GB; the 7B fits at 4–8bpw quant. Excellent secondary/anime-focused captioner, and it accepts booru tag hints to steer output.

**Qwen3-VL** (Qwen Team; dense 2B/4B/8B/32B + MoE 30B-A3B/235B-A22B) — HF: `Qwen/Qwen3-VL-8B-Instruct`, `-4B-Instruct`, `-2B-Instruct` (Instruct and Thinking variants). Released October 2025 (technical report arXiv:2511.21631); GGUF supported in llama.cpp since Oct 30, 2025; official GGUF/FP8 on HF; runs via Ollama (`ollama pull qwen3-vl:8b`). **On 12GB: run the 8B at 4-bit or the 4B at 8-bit.** Key feature: Qwen's **naive dynamic resolution** processes native aspect ratios with a 256K context. The 2B is ~1.9GB and runs on 4GB cards. Qwen2.5-VL 3B/7B remain solid fallbacks.

**Other 12GB-viable VLMs:** InternVL3.5-4B/8B (QLoRA finetune fits ~8.2GB; strong dynamic resolution + multi-image), MiniCPM-V 4.5/4.6 (~6GB, aggressive 4x/16x token compression — very efficient), Gemma 3 4B (SigLIP encoder, ~3–4GB) and 12B (at quant), Ovis2.5, Phi-4-multimodal, GLM-4.1V/4.5V, Kimi-VL, Idefics3, Florence-2 (tiny, fast, but weaker on stylized art), Moondream 2/3 (<4GB), SmolVLM2. Llama 3.2 Vision 11B fits at quant but is **photo-biased** and weaker on stylized/pixel art.

**Tooling:** `taggui` and ComfyUI captioning nodes (e.g., `1038lab/ComfyUI-JoyCaption`, `MNeMoNiCuZ/ToriiGate-batch`) for batch dataset captioning; `wdv3-timm` / `wdv3-jax` / `nawka12/wdv3-timm-bulk` for WD taggers; `transformers` 4-bit (bitsandbytes NF4), `vLLM` (AWQ/FP8), `llama.cpp`/Ollama/LM Studio (GGUF) for inference; `sentence-transformers`, `open_clip`, `timm` for embeddings.

### 3. The 16×16 Pixel Art Problem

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

## Recommendations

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

## Caveats
- **License flags:** DINOv3 (custom license — attribution + legal review); JoyCaption/ToriiGate are permissive/open but produce uncensored output; Llama 3.2 Vision under the Llama license; Qwen models Apache-2.0 (check per-repo); WD taggers permissive. DINOv2 was relicensed from CC-BY-NC to Apache-2.0.
- **API-only, not local:** Cohere Embed v4 (current multimodal-MTEB leader), Voyage multimodal, Gemini/OpenAI embeddings.
- **VRAM figures are approximate** and depend on context length, batch size, image resolution (visual tokens scale with pixels), and flash-attention. Higher input resolution rapidly increases VLM VRAM — a real concern if you upscale sprites to 256/448 before a VLM.
- **The patch-alignment trick for tiny sprites is an informed inference**, not a documented, benchmarked technique — validate on your own data before relying on it. Nearest-neighbor and integer scaling individually are well-established.
- **No single embedding model wins all tasks** (MIEB's central finding) — the dual/triple-vector approach is deliberate.
- Some cited VRAM/benchmark numbers come from vendor blogs and community guides (Unsloth, Ollama, Codersera, Eden AI) rather than peer-reviewed sources; treat throughput/VRAM claims as indicative and benchmark on your own hardware.
## What we measured instead

This file is external reading, and the corpus has since contradicted parts of
it. Every number from the store itself lives in
**[measured.md](measured.md)** — the captioner blind test, the training-pair
inventory, the fine-tuning run and the evaluation rules. Where the two
disagree, that file wins.

Two headline recommendations above are already superseded: `pad/bench.py`
contradicts the embedding stack, and JoyCaption/wd-tagger are not usable as
label sources here (measured.md §2).

## Shelf check, 2026-09-03

Eight models looked at against this corpus. Only the first two are live
questions; the rest are recorded so they are not re-surveyed from memory.

**Carrying a TODO entry now:**

- **`XHToken/Spark-X2.5-4B`** (Apache-2.0) — a merge-model arm for entry 15.
  IFEval 93.0 is the axis that matters for a schema-constrained reconcile; its
  coding/math numbers are not credible at 4B and are not why it is on the list.
  Blocked on `spark2_5` in upstream llama.cpp (ggml-org/llama.cpp#27868).
- **`facebook/sam3`** (0.9B, custom licence) — a *localising* verifier for
  entry 5, which is capped at 0.68–0.76 AUC precisely because a whole-image
  cosine cannot answer "is the knight anywhere in these pixels". Unproven on
  16–64px art; entry 5 states the spot check that decides it.

**Benchable cheaply, low prior:**

- **`tencent/WeMM-Embedding-2B`** (Apache-2.0, 2048d, Matryoshka to 256d,
  MMEB-v2 77.9) — a challenger to SigLIP2 under a new name, per the rule in
  CLAUDE.md. Two reasons the prior is low: MMEB measures document and
  natural-image retrieval with nothing in-domain, and entry 1 already showed
  the *fine-tune* lever beats the base-model lever here (`emb_pixel` won every
  in-domain test at zero re-embed cost). A 3B tower is also ~5–7× so400m's
  per-image cost over 694k. Worth an arm only if fine-tuning the winner is on
  the table.

**Ruled out, with the reason:**

- **`sentence-transformers/all-MiniLM-L6-v2`** — strictly worse than the
  `Qwen3-Embedding-0.6B` `emb_text` already runs (384d vs 1024d, 256-wordpiece
  truncation), and text embedding has never been a bottleneck.
- **`ByteDance/Ouro-1.4B`** — research-only framing, pinned `transformers<4.56`,
  no GGUF so it cannot sit behind llama-swap. § 9's failure at this size was
  reconciliation quality; looped compute is an unproven fix for that.
- **`baidu/Unlimited-OCR`** — 3B/image over 694k for a capability no stage
  consumes. Watermark and signature text is the only hook, and "never delete"
  means it could only ever produce a flag.
- **`perplexity-ai/pplx-pii-masking`** (600M, MIT) — not a pipeline stage. It
  belongs to a corpus *release* checklist: scraped reddit and OpenGameArt text
  carries handles and occasional contact details, and `focus()` keeping the
  part about the picture is not the same as stripping identifiers. Hours of
  CPU over a few hundred thousand short texts on the day that matters.

**Downstream, if video ever becomes a target:**

- **`MiniMax-H3`** (20B omni, ~15s at 24fps with stereo audio; restrictive
  community licence, GGUF via unsloth) — image-to-video over corpus rows, i.e.
  a *consumer* of this dataset rather than anything in the pipeline. Recorded
  because the corpus is built to condition a generator and this is the shape a
  video one would take; nothing here should be designed for it today. A 20B
  denoiser wants the whole card, so it is a post-`attrs` question at the
  earliest.
