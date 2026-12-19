# § 14jr. Iris-3B + LoRA + the categorical head trains at 1.64 img/s at 512² and 0.39 at 1 MP, only under full checkpointing, and the card is the limit (2026-10-20)

Gate 2 of [the first approach](../../generation/first-approach.md): does the
training step fit the 4070, and what does it cost?

**Setup.** `probes/iris_roundtrip.py --bench` runs the recipe's step on
random content, since the cost does not depend on the values:

* Iris-3B frozen in bf16, with peft LoRA at r = 64 on every block Linear
  (attention, gates and SwiGLU; 137.3M trainable with the head);
* the native-grid head is one Linear from the last block's tokens to
  4×4 art pixels × 3 × 256 logits (k = 4), trained by CE in fp32;
* text features are random tensors at the encoder's padded shape
  (300 × 12 × 2560), standing in for cached ones;
* bf16 autocast, AdamW, Iris's own activation-checkpointing policies;
* the median s/step after a quarter of the steps as warm-up, with
  `nvidia-smi` sampled every 20 steps.

Each policy other than `full` was re-run alone in a fresh process, because
an OOM inside one process leaves the next configuration short.

| display (native at k = 4) | batch | checkpointing | s/step | img/s | peak allocated | card |
|---|---|---|---|---|---|---|
| 1024² (256²) | 1 | full | 2.54 | **0.39** | 9.5 GiB | 100%, 189-195 W |
| 1024² | 2 | full | OOM | | | |
| 512² (128²) | 1 | full | 0.61 | **1.64** | 8.3 GiB | 100%, 190-199 W |
| 512² | 2 | full | 1.25 | 1.60 | 8.9 GiB | 100%, 197-199 W |
| 512² | 4 | full | 2.76 | 1.45 | 10.1 GiB | 100%, 193-196 W |
| 512² | 8 | full | OOM | | | |
| 512² | 1 | none / selective_op / selective_layer | OOM | | | |
| 1024² | 1 | selective_op / selective_layer | OOM | | | |

**It fits, and only one way.** Static memory is about 7.6 GB: 6 GB of bf16
body, plus 137M fp32 trainable parameters with AdamW's two moments. That
leaves room for full recomputation and nothing lighter, even at 512².

**The card is saturated at batch 1.** Batching buys nothing (1.64 → 1.60 →
1.45 img/s), and the per-token rate is the same at both sizes (about 1,680
and 1,600 tokens/s). So the cost is the body's FLOPs. At 512², a day of card
is 142k images. At 1 MP it is 34k. One pass over 1.85M gated rows is 13
days at 512² and 55 at 1 MP. The anneal on the owner's 3,161 human 4s and 5s
is minutes either way.

**What this means for the recipe.** Train on 128² native crops at k = 4,
and keep 1 MP for a short final stage, if one is wanted at all. Gate 4's
"day of card" is 142k crops. FP8 is not an answer here: it ties bf16 in
training (§ 14il).

**Text features cannot be cached corpus-wide.** One caption is 12 hidden
layers × 2,560 × bf16 = 61 KB per token. Measured with Qwen3-VL's tokenizer
on 20,000 live rows, `merged` captions are 57 tokens at p50 and 89 at p99,
`florence2` 92 and 194, `qwen3-vl` 29 and 72, and the template adds 5. So a
`merged` caption is about 3.8 MB at its real length (18.4 MB padded), and
1.85M of them is about 7 TB. The encoder is 8 GB and does not share the
card with an 8.3 GiB step. So text has to be encoded in chunks that swap
with training on the card, or cached only for a subset (the ≥ 4 anneal
set). That choice is gate 3's to make. What it costs is a chunk-swap
overhead nobody has measured yet.
