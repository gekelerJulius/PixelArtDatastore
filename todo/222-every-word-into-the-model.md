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
* **Time** — about a day of code and CPU checks, an hour of card for the captioner bake-off, then 30-60 card hours
  of captioning (the binding cost), then a warm-started fork of a few hundred train-min.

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

**The bake-off** (about an hour of card, the batched rate under vLLM): 500 windows and 200 whole images. Arms:
Qwen3-VL-2B with and without the nouns, Qwen3-VL-4B with the nouns, and florence2-large. Read three things:
- CLIP retrieval of the own image (§ 14kp's method; not SigLIP, since the nouns come from SigLIP);
- invented nouns per caption, by § 14fr's Qwen yes/no;
- img/min at the card's utilisation.

Take the cheapest arm that is level with the best on retrieval and not worse on invented nouns. Kill-gate a prompt
on 50 rows before the 700.

**The cache:** caption strings by row, beside the window vectors (`crop_cap`, written as `crop_sig` is), plus the
whole images' new descriptions. Images go in at an integer NEAREST upscale on black, with the medium named (§ 14ex)
and the background called clear (§ 14ew).

**Where:** the home card costs nothing, if it is back (todo 219: it went offline on 2026-12-13). On Colab T4s,
1.7M at 500-1,000 img/min is 30-60 h, roughly 40-80 CU. Measure the T4 rate in the bake-off before budgeting.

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
2. The bake-off (after the decay tail; one card job at a time). Colab refused a second T4 beside the training
   one twice on 2026-12-17, as it has refused every second runtime before.
3. Captioning, on the chosen card.
4. The fork, read at its evals on the whole-image caption bench (part 42's finding 6), paired by row against
   one3_pyr13's best.
