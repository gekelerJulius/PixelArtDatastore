# 222. Every row its own caption, and every word into the model

* **Status quo** — one3_pyr13: 80.1% of the 9.77M training rows are windows whose caption is a noun bag off their
  own SigLIP2 vector. Among 134, it finds its own image at top-1 .19 against .49 for a whole image's composed
  caption. The caption reaches the net as one pooled vector, its parts summed, in one token
  ([part 42](../docs/generation/palette-index/coarse-to-fine/8-any-vs-raster/42-what-could-still-stop-pyr13.md)).
  A draw finds its own caption in the top 5 of 252 at 8%, the reals at 44%.
* **Improvement** — every image and window captioned from its own pixels, and the caption fed word by word through
  a small frozen LLM into the trunk's joint attention. Yardstick: cap_follow_top5 on a whole-image caption bench (at
  least 256 rows, a second judge from another family), paired against one3_pyr13's best checkpoint, with
  cap_dino_fd32 as the guard (no more than 1.0 worse).
* **Code ready** — the bake-off: `probes/palette/captioner_bakeoff.py`, its 700 rows rendered and tagged
  (2026-12-17; 9.1 tags a row). The rest no. The window-vector cache (`Data.crops`, `crop_sig.npy`) is the
  pattern for the caption cache.
* **Time** — about a day of code and CPU checks. The captioner bake-off runs on Kaggle's free T4s. Then captioning:
  an estimated 10-19 L4 hours (17-32 CU, the binding cost, measured in its first 10 minutes), or Kaggle's free weekly
  T4 hours if a T4-capable engine is fast enough there. Then a warm-started fork of a few hundred train-min.

Planned with the owner on 2026-12-16, after the weakness review. The owner prefers the correct, principled fix over
a cheap one that turns into patchwork. Start once one3_pyr13's decay tail has ended, and fork from its last
checkpoint.

## A. A caption of its own pixels for every row

**What to caption:** the ~755k windows in the crop cache (`crop_done.npy`), plus the whole images with no
description (48% of 1.95M, ~0.94M), about 1.7M in all. A whole image that has a description keeps it.

**The captioner: decided by a bake-off, from what is measured.**

| captioner | rate (home card, llama.cpp) | quality | source |
|---|---|---|---|
| Qwen3-VL-8B Q8 | 240 img/min | reference | § 14ja |
| Qwen3-VL-4B Q8 | 357 | level with 8B on the subject, +0.004 [-0.031, +0.040] | § 14ja |
| Qwen3-VL-2B Q8 | 483 | -0.070 [-0.110, -0.031] on the subject | § 14ja |
| florence2 detailed | ~620 (10.3 rows/s) | retrieval R@1 .615 against Qwen full .613 | § 14ij, § 14kp |
| MiniCPM-V 4.7, Eagle2.5, WeMM, others | | lost | § 14jm, § 14cd |

The section links are in [captioners](../docs/measured/captioners.md). florence2 contradicts its own title on a
detail in 18.5% of pairs (§ 14ko) and takes no prompt. The rate is in the decode: 465 s against 62 s of prompt for
the 4B (§ 14ja). So **ask for ~25-35 words**, about what the text encoder's window holds, which should roughly
double any model's rate. Newer small models (ArgusVLM-2B, AuroraEdge-V-2B, jina-vlm) have no clean captioning
comparison yet. One may take a bake-off slot.

**Priming with the nouns.** The noun head is the most precise tagger we have: 0.877 precision at 0.35 against
wd-tagger's 0.753 (§ 14jd). Handing the captioner the head's tags ("likely present, verify against the image")
could make the subject more reliable. Extra inputs have hurt before, though: a merge given Qwen lost 0.035 (§ 14hu),
and neighbour keywords lost 0.164 (§ 14di). The risk is that the captioner repeats the ~12% of wrong tags. So
measure it. The tags stay a part of their own in the caption either way.

**The lineup, cut to the arms that can win** (2026-12-17, from what is measured here and from public numbers):
- **Qwen3.5-2B, with and without the nouns**: the cheap candidate. It replaces Qwen3-VL-2B, which is the same size
  and cost, lost 0.070 on the subject here (§ 14ja) and trails it on the vendor's own table: HallusionBench 58.0
  against 54.9, VLMsAreBlind (low-level shapes and lines) 75.8 against 50.0, MMMU 64.2 against 61.4
  ([model card](https://huggingface.co/Qwen/Qwen3.5-2B/blob/main/README.md)). Two prompts on one model load.
- **Qwen3-VL-4B, with the better prompt**: the bar, being level with the 8B here (§ 14ja).
- **Qwen3.5-4B only if the 2B falls short of the bar**: the same cost as the bar, so it can only matter then.
- **Dropped:** florence2 takes no prompt, so it cannot be held to the encoder's window, told the medium (§ 14ex) or
  the clear background (§ 14ew), or primed, and it contradicts its own title in 18.5% of pairs (§ 14ko). Its edge
  is speed, which a batched 2B decoder matches. SmolVLM2 and Moondream caption worse in public comparisons, and
  InternVL3.5-2B and LFM2-VL have no captioning result that beats Qwen at this size.
- **Not Eagle2.5, despite its small-art lead.** It beat qwen3-vl by +0.103 [+0.037, +0.168] below 32 px drawn
  size and lost about 0.10 above (§ 2d, § 14ch). In v3 every window is 128 px, and 1.2% of whole images are under
  32 px, so 0.24% of the rows (`probes/palette/v3_sizes.py`, 2026-12-17). The flip cannot pay for a model.

**On Kaggle's free T4s, at no CU** (owner's account, 2026-12-17). A caption does not depend on the hardware, so
the arms run on the probe's transformers engine (`--engine hf`, fp16), two at a time, one per T4, and the judge
in 4 bit. The 700 rows are the private Kaggle dataset `pad-bake`. The CLI goes through `scratchpad/kgx/kg`,
which skips the CLI's own login check: that check sends the token in a request body, where the network proxy
cannot put it. This container's CPU, running llama.cpp, is the fallback. It took 75-120 s a caption while the
ladder ran beside it. The rate on the captioning card is read in that job's first 10 minutes.

**The bake-off**: 500 windows and 200 whole images. Read three things:
- CLIP retrieval of the own image (§ 14kp's method; not SigLIP, since the nouns come from SigLIP);
- invented nouns per caption, by § 14fr's Qwen yes/no;
- img/min at the card's utilisation.

Take the cheapest arm that is level with the best on retrieval and not worse on invented nouns. Kill-gate a prompt
on 50 rows before the 700.

**The cache:** caption strings by row, beside the window vectors (`crop_cap`, written as `crop_sig` is), plus the
whole images' new descriptions. Images go in at an integer NEAREST upscale on black, with the medium named (§ 14ex)
and the background called clear (§ 14ew).

**Where:** the home card costs nothing, if it is back (todo 219: it went offline on 2026-12-13). On Colab, an
**L4, not a T4**:
- vLLM's Qwen3-VL vision path refuses compute capability 7.5 ("Min capability: 80",
  [vllm#26297](https://github.com/vllm-project/vllm/issues/26297),
  [#29743](https://github.com/vllm-project/vllm/issues/29743)), and Qwen3.5 hangs on a T4
  ([#36589](https://github.com/vllm-project/vllm/issues/36589)). A T4 means transformers in fp16, unbatched in
  effect, and Qwen's fp16 overflow risk.
- An L4 costs about 1.7 CU an hour against the T4's 1.2-1.3 (measured here: ~1.1 CU for 50 min;
  [third-party table](https://mccormickml.com/2024/04/23/colab-gpus-features-and-pricing/)). It brings bf16,
  FlashAttention 2 and about twice the T4's tensor throughput.

**Expected rate, to be measured:** no public img/min figure exists for a 2B VLM on vLLM. By arithmetic, a batch of
256 at ~140 tokens a row (prompt, up to 64 image tokens, ~45 out) is about 40 ms a decode step on an L4. Weights,
KV reads and compute each take ~13-15 ms. That makes 1,500-3,000 img/min, so 1.7M is 10-19 h, or 17-32 CU, against
the 40-80 CU budgeted from llama.cpp's 483 img/min.

The levers, in order:
1. Batch wide (`max_num_seqs` 256), with automatic prefix caching for the shared instruction.
2. The smallest integer NEAREST scale that keeps the medium legible, with the image tokens capped. The CPU
   bake-off fixes this.
3. `max_tokens` about 60.

If the first 10 minutes read under 1,000 img/min, stop and rethink before spending the rest. Kaggle's free tier
(about 30 h a week of two T4s) is a zero-cost fallback for a T4-capable path, and needs the owner's account.

## B. Every word into the model

The design recent text-to-image models share, at our size:
- Sana reads Gemma-2-2B's states ([arXiv 2410.10629](https://arxiv.org/html/2410.10629v2)).
- i1 reads Qwen3's last-layer states ([arXiv 2606.11289](https://arxiv.org/pdf/2606.11289)).
- SeFi-Image reads Qwen3-VL's language model in joint attention ([arXiv 2606.22568](https://arxiv.org/pdf/2606.22568)).
- A deep-fusion study runs layer-wise shared self-attention over a frozen LLM
  ([arXiv 2505.10046](https://arxiv.org/html/2505.10046v1)).
- A decoder-LLM study found normalised hidden states averaged over layers beat any single layer
  ([arXiv 2506.08210](https://arxiv.org/html/2506.08210v1)).

1. **Encoder.** Qwen3-0.6B (1.7B if the card holds it), frozen, fp16, run each step on the batch's captions. It
   cannot be precomputed: the caption is composed afresh each step, with each part dropped at `KEEP` (title, view,
   desc, tags, author, and for a window its scene's caption), and 10% of rows dropped whole for guidance.
   Precomputed states for 10M rows would also be about 1 TB. Its features are normalised hidden states averaged
   over layers, up to 96 tokens. Cost, estimated: 64 x ~80 tokens is ~5 TFLOP a step, +6-10% step time and ~1.2 GB
   of card (the T4 holds 12.7 of 15 GB today).
2. **Joint attention.** The word tokens join the trunk's sequence: 1,024 block tokens, 64 slots, the taste and place
   tokens, and up to 96 words. Each word is projected 1024 -> 512 (LayerNorm, Linear) and gets a type embedding.
   Every image token reads every word in every block, at about +9% attention cost and no new blocks. Shared block
   weights first; MMDiT's separate text weights are the option if they saturate.
3. **adaLN.** The masked mean of the word tokens, with taste and place, gives each block a shift and scale,
   initialised at zero (DiT's finding for a global condition, part 42's finding 4).
4. **Removed:** the SigLIP caption token and the image-vector rows (text_share 1.0). Once every row has a caption,
   the image vector is only a read-back (rule 15).

**Warm start.** Fork from one3_pyr13's last checkpoint: plan, palette and pixels carry over. The word tokens' keys
get a learned per-head logit bias initialised at -8, so the fork first reads as its parent's unconditional path and
learns to open the words. Only the caption to plan mapping is relearned; pyr6 relearned its top code within about an
hour (part 40).

**Not doing:** cross-attention layers (more weights, and the words are never refined), fine-tuning the encoder (card
memory, forgetting), or SigLIP2's text tower as the encoder (it stops at 64 tokens, and only its pooled output was
ever trained).

## Prior evidence

Per-word tokens tied with the pooled vector once
([caption pressure](../docs/generation/palette-index/caption-pressure.md), G7: 15M, 30 min, 50k scenes). That model
followed no condition at all, not even the image's own vector (R@1 .018). one3 reads its condition: the caption
gives 1.24 nats of the image vector's 1.91 at the 1 x 1 code (todo 221). The tie's premise has changed, and rule 10
says a short run's tie does not rule a lever out.

## Order

1. CPU: the caption-cache reader, the online composer, the encoder wrapper, the joint-attention tokens, adaLN and
   the warm start, each with a test. The fork must read as its parent (held CE within noise) before a step.
2. The bake-off on Kaggle's free T4s, beside step 1. It uses no CU, so it no longer waits on the decay tail or on
   Colab's refusal of a second runtime (twice on 2026-12-17).
3. Captioning, on the chosen card.
4. The fork, read at its evals on the whole-image caption bench (part 42's finding 6), paired by row against
   one3_pyr13's best.
5. The front-only contrastive term (`Train.contrast_front`) as one more arm of the fork, moved here from after
   one3_pyr13's tail (owner, 2026-12-17): the term acts on how much the first state reads the caption, and this
   fork replaces the path the caption enters by, so a read on the old path would not carry over. Kill-gate it
   first: 30 min, then `probes/palette/one3_front_gap.py` must show the own-against-shuffled gap widening past
   its CI before the control and the draw evals are paid for. The old marker (`0.5 1.0 1.5 3e-5`) is kept at
   `scratchpad/abbak/one3_pyr13_colab/ab_front`.
