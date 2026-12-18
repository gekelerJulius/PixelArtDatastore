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
* **Code ready** — yes (2026-12-18). Part B: `pad/gen/words.py` (encoder, composer, cache, medium strip),
  `one3.Net` with `arch.words`, `Data.draw` / `caption_words`, recipe `one3_words.toml`, `colab/run_words.sh`, tests
  in `tests/test_gen_one3_words.py`. The fork gate passes (below). Part A: `probes/palette/v3_captions.py` (order,
  pack, run, merge), running on Kaggle since 2026-12-18 01:10.
* **Time** — captioning on Kaggle's free T4s: ~600 img/min on two cards, so ~400k rows a 11 h run and the 2.7M rows in
  about 7 runs (2-3 weeks of the weekly quota). The fork starts on the first ~500k (owner 2026-12-18: train on a
  Colab T4): 6 train-h, about 8 h of T4 with staging and evals, ~10 of the 15.5 CU left.

## Where it stands (2026-12-18)

**Every row is captioned afresh, whole images included.** The home store's caption text is off line with the home
machine (todo 219), and data v3 on HF holds only the segments' SigLIP2 vectors, so no whole image can keep its
description as text. `v3_captions.py rows` orders 2.7M rows: one3.bench's 256 held rows first, then the 753,451
encoded training windows and the 1,946,008 whole training images interleaved at the pool's window share (0.801),
which `Data.draw` keeps. Any prefix of the order is a sample the run can draw.

**The captioner: Qwen3-VL-4B with no tags in the prompt (q4), on vLLM.** It is level with the tag-primed q4n on
retrieval (-0.017 [-0.053, +0.019] R@1 within kind), 27% faster, and needs nothing but the pixels. The judge
(Qwen3-VL-8B) then read q4 inventing 0.359 nouns a caption against q4n's 0.820, so the tags buy fiction, not
accuracy ([captioners § 14kq](../docs/measured/captioners/14kq-qwen3-vl-4b-untagged-writes-the-v3-captions.md)). vLLM
refuses its
vision path on a T4 only for flash attention: with the encoder on torch SDPA (`mm_encoder_attn_backend`) one Kaggle
T4 wrote the 700 bake-off rows at 304 img/min, against 168 on transformers, and 91% of its captions were the
transformers engine's word for word (fp16 rounding moves the rest). An L4 on vLLM read 739-893 img/min (q4n at 64 and
256 sequences, q4 at 256; 1,057 at 256 px), all at 100% utilisation: at its measured 2.73 CU an hour, 2.7M rows would
cost ~150 CU, so the free T4s do it.

**The fork reads as its parent.** `probes/palette/one3_words_fork.py` on lr_x04_taste (32 bench rows, tags-only
captions, paired by row): the fork's held CE minus the parent's on no caption, pix +0.00000 [-0.0000001,
+0.0000001], pal -0.00004 [-0.0001, -0.000003], plan -0.00005 [-0.0002, +0.00004]. The parent's own caption vector
reads pal -0.031 [-0.065, -0.003] and plan -0.174 [-0.416, -0.018] against no caption: what the words must win back.

**The run starts before the captioner ends** (owner, 2026-12-18: the noun lists are a fair caption, and a start on
them compares the architectures alone). Every whole image and encoded window trains (`Data.words_pool`). A row the
captioner has not reached yet trains on its tags alone. Each merge of new captions is swapped into the VM
(`hf_ctl.py`'s `PAD_KEEP`), and the trainer reads it again within two minutes. Evals report `cap_have`, the bench's
share with a caption: an eval before the bench's captions land reads tags only, so it is not comparable to one after.
The first cache is the bake-off's 700 q4 captions, 23 of them bench rows. The run went up on a Colab T4 at 06:48
UTC: FH 6, an eval every 120 train-min, about 10 CU.

**The first leg (2026-12-18).** Captioning job 1 (250k rows, the bench among them) merged at 08:54. That left 9.3%
of the training rows captioned and all of the bench. Two things followed:
- *A torch.compile crash.* The longer word lists made the dynamic graph's backward fail a stride check (09:05), and
  the retry ran eager. Fix: the encoder pads a batch to a 32-token bucket, the net compiles static, and `--fit`
  measures the longest caption.
- *The eval read sentences the run had not trained on.* At 3720 train-min, against the parent's 3600:
  - captioned DINO FD32 34.3 (27.4), CLIP 12.9 (10.0);
  - follow top5 0.027, at chance, while the reals' own captions read 0.859.

  `probes/palette/words_cond.py` measured it at step 211224 (raw weights, 64 bench rows, paired by row; CIs 95%),
  after 800 steps on tags alone:
  - tags against no words: front1 −1.25 [−1.56, −0.92], plan1 −0.82 [−1.69, −0.12];
  - the sentence alone against tags: front1 +1.62 [+1.20, +2.02], plan1 +2.77 [+1.59, +3.53]. That is worse than no
    words at all (plan +0.23 [+0.11, +0.37]).

  At step 211916 (the first leg's end, about 650 steps at 9% sentences) the same probe reads:
  - the sentence alone against tags: front1 +0.52 [+0.29, +0.76], plan1 +0.65 [+0.17, +1.29];
  - against no words it now helps: front1 −0.90 [−1.15, −0.64], plan1 −0.83 [−1.71, −0.19];
  - sentence and tags against tags: front1 +0.07 [−0.07, +0.21], level within about a sixth of the tags' own gain.

  The path works, and a sentence it has not trained on misleads the plan, less with each step of exposure. So run2 forks
  the first leg's last.pt (step 211916, 10:31) with `train.cap_share` 0.5: half of each draw, and of the taste
  tilt's, from the captioned rows.

**run2 (2026-12-18, 10:31 to 16:35).** One reclaim at 3923 train-min cost about 100 steps. It ended at step 214085,
3960 train-min. Its evals, beside the first leg at 3720 and the parent at 3600:

| metric | parent 3600 | 3720 | 3840 | 3960 |
|---|---|---|---|---|
| captioned DINO FD32 | 27.43 | 34.30 | 29.16 | 28.82 |
| captioned CLIP FD32 | 9.96 | 12.88 | 10.73 | 9.63 |
| stat_gap | 0.731 | 0.904 | 0.723 | 0.751 |
| struct AUC | 0.765 | 0.739 | 0.740 | 0.736 |
| named AUC | 0.700 | 0.746 | 0.699 | 0.696 |
| follow top5 (reals 0.859) | 0.079 | 0.027 | 0.070 | 0.070 |
| held plan1 / front1 | – | 2.24 / 2.21 | 1.64 / 1.58 | 1.56 / 1.43 |

Oversampling the captioned rows undid the first leg's loss within 120 train-min, and CLIP FD32 ends below the
parent's. The draws do not follow their captions any better: follow top5 stays at the parent's level, far from the
reals'. Most training rows still carry only tags, so the full test of the path waits for the remaining captions.

**Next (owner, 2026-12-18).** Colab stays off until captioning jobs 2 and 3 are merged. Then the next run forks
run2's best.pt on the merged captions, with follow top5 as its yardstick.

**Captioning job 2 (2026-12-18, 08:50 to 20:05).** It wrote 381,656 captions in 11.2 h (34k rows/h on two T4s) and
missed 18,344 rows, all in its last shard. The merge holds 632,333 rows, so 581,890 of the 753,667 windows have a
caption (77%). It is on HF as `pad-data` `v3/caps.npz`, with each job's raw jsonl in `v3/caps_raw/`. Job 3
(dataset `pad-cap-2`) holds the 171,777 windows left: shard 025's misses, listed by `done.json`, plus order rows
650,000 to 803,433. It caps itself at 7 h. Kaggle refused it at 20:26: the weekly 30 GPU-hours were used up. A loop
retries the push every 20 minutes until the quota resets.

**Where run2 loses the caption (2026-12-18, 21:11 to 22:34, the last 1.8 CU).** Two reads of run2's best.pt, 3960
train-min. The first is `probes/palette/words_cond.py` on the CPU: 64 bench rows, raw weights, paired against the
first leg's end at 211916. Sentence alone against none: front1 −1.18 [−1.45, −0.92] (was −0.90), plan1 −1.32
(−0.83). Sentence against tags: front1 +0.17 [−0.10, +0.42] (+0.52), level with the tags; plan1 still +0.66.
The sentence's gap to the tags closed two thirds in ~2,000 steps at half the draw captioned. The palette barely
reads any text: pal −0.05 under the sentence, −0.07 under tags. The second is `one3_ladder.py`, which now reads a
words recipe, on a T4 (`colab/run_ladder_words.sh`, then the L4 swap). The 256-row bench at the eval's sampler,
follow on the sentence, paired by row:

| rung | top5 | MRR | DINO FD32 | against L0 |
|---|---|---|---|---|
| L0, the free draw | .078 | .065 | 29.3 | |
| L4, the real plan | .129 | .100 | 20.8 | +.051 [+.004, +.098], not material |
| L5, the real plan and palette | .438 | .323 | 19.3 | +.359 [+.293, +.426], material |
| reals | .859 | .737 | | |

- **The drawn palette is where the caption is lost.** The real plan buys most of the realism (DINO 29.3 to 20.8)
  and little follow. The real palette on top of it buys follow (.129 to .438) and little DINO. On the sheet
  (`pad-runs` `words/run2/ladder/s32/sheet.png`; columns real, L0, L5, L4), L4 has the real layout in the wrong
  colours, often magenta or purple. The sentences name colours, so the ruler weighs colour heavily, but the
  colours a caption names are part of following it.
- **This overturns 221's branch 1 for the words model.** On one3_pyr13's vector ruler (reals .438) L5 bought
  nothing. The sentence ruler (reals .859) resolves the palette's share. On one3_pyr13, rm2 at L5 read .091 at 252
  rows (CPU, `scratchpad/sched/b252`), so the remasking sampler was dropped from this run for the L4 rung.

**The palette probe (2026-12-18, CPU; owner: hold run3 until it reads).** `probes/palette/words_pal.py`, 64 bench rows,
the palette wholly hidden. Slot 0 (the commonest colour) reads 4.5 to 4.7 nats a channel (uniform 5.55), its expected
colour 113 to 134 RGB from the real one. The sentence's gain, front state (everything hidden), raw weights:

| slot, caption − none | 211916 (first leg's end) | 214085 (run2's best) |
|---|---|---|
| s0 | −0.137 [−0.246, −0.048] | −0.227 [−0.351, −0.116] |
| s1 | −0.096 [−0.181, −0.023] | −0.248 [−0.355, −0.142] |

- **It learns, at the plan's pace and from a low base.** Over the same ~2,200 steps plan1's gain grew 60% (−0.83 to
  −1.32), slot 0's 65% and slot 1's 160%. Not blind: no structural block.
- **The headroom is large.** 98% of bench sentences name a colour. The nearest named one (a 45-word lexicon) sits 101
  RGB from slot 0, against 137 for the training mean and 128 for the net; on 4,000 training rows 84 against 148. A
  ridge from the mean Qwen3 state reads 126: the net matches a linear read, a sixth of the named colours' headroom.
- **Why slowly** (unmeasured): slot 0 is 3 of the palette's 192 averaged tokens, ~0.5% of a phase A row's loss
  (each plan level has its own mean), and a 256-way channel token shares nothing between neighbouring values.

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

**As built (2026-12-18).** The encoder is Qwen3-0.6B (1024 wide, 28 blocks), each block's states layer-normed and
averaged, padding as zero rows; on the card fp16, on the CPU bf16. A row's text is its caption (KEEP 0.9) and its
tags off its own vector (0.4), at least one; guidance drops both on 10% of rows. Words get a learned position
(`wpos`) beside the type embedding. adaLN is adaLN-single (PixArt-alpha): one Linear from the mean word, taste and
place, plus a per-block table, both zero, so 1.65M new parameters in all. The bias goes in as SDPA's float mask, the
sequence padded to a multiple of 8. The vector token stays in the sequence as the no-caption token the parent drew
from. Draw evals on this path draw from the caption only (cap_*), half the old eval's draws.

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
