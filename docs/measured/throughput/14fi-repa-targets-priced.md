# § 14fi. REPA's per-patch target is cheap on the fly: a small DINO is ≤3% of a step, and only SigLIP2 at 384 is the problem

2026-09-28, `probes/repa_targets.py`, ~4 min of card with the pipeline stopped. TODO 90.

**Question.** `sprite-model.md` proposed the stored `emb_image` as the REPA
target. REPA aligns each patch of the DiT's hidden state to the encoder's
feature *for that patch*, and `emb_image` is one pooled SigLIP2 vector an
image, so it serves REG's global token and nothing else. What does each
per-patch alternative cost? On the fly, the cost is the encoder's share of a
train step. Cached, it is bytes on disk.

**Method.** Each encoder ran forward only, batch 64, on random tensors at the
input a 128-stage sprite becomes. A ViT's cost does not read the pixels, and
the loader already decodes for the DiT. The DiT is a stand-in: a 302M pre-norm
transformer (24 × 1024) at 256 tokens (128 px at patch 8), bf16, AdamW, batch
16, since 32 does not fit 12 GB without activation checkpointing. PixelDiT's
pixel-level blocks add work, so the stand-in is a floor on the real step, and
every share below is an upper bound. The card was read mid-loop.

| Target | Tokens | img/s | Card | Share of a step |
|---|---|---|---|---|
| stand-in DiT, train step | 256 | **68.0** | 100%, 195 W | - |
| SigLIP2 so400m @384 (the stored model) | 729 | 61.7 | 100%, 199 W | **52%** |
| SigLIP2 NaFlex, 256 patches (16×16) | 256 | 212.7 | 100%, 199 W | 24% |
| SigLIP2 NaFlex, 64 patches (8×8) | 64 | 829.8 | 97%, 194 W | 7.6% |
| DINOv2-B/14 @224, REPA's default | 257 | 895.6 | 20% | 7.1% |
| DINOv2-S/14 @224 (16×16) | 257 | 2,664 | 1% | 2.5% |
| DINOv3-S/16 @256 (16×16) | 261 | 1,964 | 34% | 3.3% |
| DINOv3-S/16 @128 (8×8) | 69 | 7,839 | 1% | 0.9% |

The small DINOs are launch-bound at batch 64 (1-34% utilisation), so their
rates are floors and their shares are even smaller than shown. **The
entry's premise holds for SigLIP2 at 384 only.** 61.7 img/s forward-only is
the same number as the § 14v corpus pass (61.5), so that pass was never
decode-bound: the 384 encoder *is* the ceiling. On the fly it would halve the
DiT's rate. Every other option costs a quarter of a step or less.

**Cached** (fp16, `--cache`). The sets are what fits stages 32-128 in § 14fh:
train tier 206,440 and `sprite-pretrain` 1,409,112.

| Grid | 1152-d (SigLIP2) | 384-d (DINO-S) |
|---|---|---|
| 1×1 (what `emb_image` is) | 2.2 KB; 3.2 GB pretrain | 0.8 KB |
| 4×4 | 36 KB; 7.6 GB train, 51.9 GB pretrain | 12 KB; 17.3 GB pretrain |
| 8×8 | 144 KB; 30.4 GB train, 207.8 GB pretrain | 48 KB; 69.3 GB pretrain |
| 16×16 | 576 KB; 831 GB pretrain | 192 KB; 277 GB pretrain |

A cached SigLIP2 grid also costs a pass at 61.7 img/s: 56 min for the train
tier and 6.3h for `sprite-pretrain`. It then pins the target to one crop and
one augmentation, so a flipped sample would align to the unflipped image's
features (TODO 93). **Caching is dominated.** It buys back at most the 2.5-3.3%
that a small DINO costs on the fly, and it pays tens of GB, hours of card and
a frozen augmentation for that.

**What this decides.** It decides cost only. Which target *aligns* best is still
the build-step-5 bench that TODO 90 specified, now on a priced shortlist: none,
REG on the stored `emb_image` (free), DINOv2-S or DINOv3-S on the fly, DINOv2-B
(REPA's default), and NaFlex at 64 patches. NaFlex at 256 patches and SigLIP2 at
384 enter only if the cheaper options lose by more than the entry's 10%. One
caution for that bench: its yardstick, FD-DINOv2, is read by the encoder that a
DINOv2 target aligns to. So also report FD on a second encoder (SigLIP2 pooled),
or DINOv2's win is partly the metric agreeing with itself.
