# § 14il. Entry 129 closed: FP8 on SigLIP2 is +37% compiled, 0.62x eager, and moves the stored vectors as far as a wrong resize does (2026-10-13)

Entry 129's third workload, the stored embedder. `probes/fp8_siglip.py`, one
arm per process, pipeline stopped, llama-swap unloaded: the forward alone at
the stage's batch of 32, then `embed.image_batches` over 2,000 images in 840
proved families (`bench.evalset(source="variants")`), 1,973 of them with a
vector in `emb_image`. FP8 is torchao 0.18 dynamic activation + weight,
PerRow, on the vision encoder's Linears.

| arm | forward img/s | card | peak | 1-cos to stored, mean (95% ub) | p1 cos | min cos | family top-1 | against fp16, 90% interval |
|---|---|---|---|---|---|---|---|---|
| fp16, eager (what wrote `emb_image`) | 63.3 | 100% | 2.72 GiB | 0.00000 (0.00002) | 0.99906 | 0.99897 | 0.8740 | - |
| bf16, eager | 63.9 | 100% | 2.72 | 0.00010 (0.00018) | 0.99600 | 0.99559 | 0.8680 | -0.0060 [-0.0111, -0.0010] |
| bf16, compiled blocks | 71.1 | 100% | 2.68 | 0.00005 (0.00013) | 0.99600 | 0.99534 | 0.8705 | -0.0035 [-0.0074, +0.0000] |
| FP8, eager | 39.5 | 100% | 3.39 | 0.00235 (0.00244) | 0.98964 | 0.97969 | 0.8655 | -0.0085 [-0.0146, -0.0025] |
| FP8, compiled blocks | **97.3** | 100% | 2.26 | 0.00223 (0.00233) | 0.99067 | 0.97549 | 0.8630 | **-0.0110 [-0.0173, -0.0050]** |

**Speed.** Compiled, FP8 is 97.3 img/s against bf16's 71.1: **+37%**, and
+54% on the eager fp16 the stage runs. Eager it is **0.62x** of bf16 (39.5
against 63.9) with the card at 100% in both - torchao's quantised Linear pays
its scaling and casts op by op - so FP8 without `compile()` is a loss, the
same sign entry 129 saw eager on EoMT's trainer (0.76 against 0.54 s/step).
Compiling alone is +11% on bf16. Memory is not a reason either way: 2.3-3.4
GiB of 12.

**It is not equivalent.** The mean loss looks small - 0.0022, upper bound
0.0023, under half of § 14s's ±0.005 scale - but the tail is not: p1 is
0.9907 (a loss of 0.0093, 1.9x the scale) and the worst image 0.975, where a
re-run of fp16 itself bottoms out at 0.99897. And it shows on the embedder's
own eval: family top-1 **-0.0110 [-0.0173, -0.0050]** against fp16, paired,
resampled by family, 42 items changed. That is the whole of the -0.010 that
§ 14eo counted as the cost of the wrong final resize, and the interval
excludes zero. So FP8 SigLIP2 is a different embedder by this repo's own
bar: it would need a re-embed of every stored vector to buy 37% on a stage
with 7,168 rows pending.

**bf16 is not free here either.** It is the default for a model loaded
fresh, and SigLIP2 is the case the default's "or fp16 where a model ships in
it" exists for: eager bf16 against the stored fp16 is p1 0.9960 and top-1
-0.0060 [-0.0111, -0.0010] (30 items), for a forward that is the same speed
(63.9 against 63.3). bf16 has 8 bits of mantissa to fp16's 11, and families
that sit at cos 0.99 to their neighbours are decided in those bits. The
compiled bf16 arm's interval touches zero, so the size of this is one or
two thirds of a percent and not sharper than that.

**One Linear turns it to NaN.** Quantising every encoder Linear gave 2,000
NaN vectors of 2,000 at 100.9 img/s - a rate for a broken model, and
`bench.retrieval_hits`'s finite check is what caught it. Quantised alone,
block 0's `fc1` is the only one of the six kinds and the only one of the 27
blocks that does it; PerTensor on everything is finite but worse (mean cos
0.9945 on 32 images). The table's FP8 arms leave block 0 in bf16.

**The stage rate on 2,000 images is not quotable.** `image_batches` read
40.9 (fp16), 40.7 (bf16), 41.5 (bf16 compiled), 29.3 (FP8) and 32.2 img/s
(FP8 compiled) with the card at 43-75%: the run is short enough that
spawning the prep pool and, in the compiled arms, the compile itself are in
it. § 14v's 61.5 img/s over 6,000 images is the stage's rate, and it sits
at the eager forward's 63.3 - so a compiled fp16 forward is the one free
thing left here, bounded by § 14dr's prep ceiling of ~60, and nothing is
waiting on it.

**The rule** (CLAUDE.md, "Taking the GPU"), with entry 129's EoMT-L numbers
(todo/done/129): FP8 is for *inference* of a ViT-L-or-larger encoder whose
output nothing has stored, compiled, and checked for NaN - +9-19% on EoMT-L
at bf16's cut quality, +37% on SigLIP2's forward. It is never for training
at our batch sizes (ties bf16 at 0.44 s/step, frees no memory) and never for
a stored embedder, which stays in the dtype that wrote its table.
