## 129. FP8 against bf16 on the 4070: when it can, and when it should, replace the default

* **Status quo** — bf16 autocast with TF32 is the default on the card
  (CLAUDE.md, 2026-10-06). The 4070 is Ada (sm_89), which has FP8 tensor
  cores (e4m3/e5m2) at roughly twice the dense bf16 rate on paper. Nothing
  here has used FP8, and `torchao` is not installed. Whether that paper 2x
  survives our shapes is unknown: the overhead of casting and scaling, small
  matmuls, attention left in bf16, a model that is not GEMM-bound, and a
  12 GB card where memory and not compute may bind.
* **Improvement** — one probe that turns into a rule written into CLAUDE.md,
  of the form "FP8 for X when Y, bf16 otherwise". It runs FP8 (`torchao`:
  `convert_to_float8_training` for training, float8 dynamic-activation
  weight quantisation for inference) against bf16 on the workloads that
  actually run here. Per arm, report four things, each with `nvidia-smi`
  utilisation and peak memory beside it:
  * **speed:** step/s or img/s at the largest batch that fits;
  * **memory:** peak memory;
  * **quality on the workload's own yardstick:**
    * training: fair held x/101 on `val_cards`, from the same seed and the
      same steps;
    * inference: output agreement with bf16 (cos of embeddings, or IoU of
      masks), and the stage's own eval where it has one;
  * **equivalence:** a "no difference" claim needs a TOST bound, quoted as a
    fraction of a known-meaningful gap. On `val_cards` that is the 3-card
    spread between cards runs. On embeddings it is § 14s's ±0.005 cos
    scale.

  The workloads:
  1. **Training, a mid-size ViT.** The entry 127 EoMT-L fine-tune (or the
     Swin-T cards trainer, to have a number before 127's trainer exists),
     2k steps per arm.
  2. **Inference, a big encoder.** EoMT-L / DINOv3-L forward, at batch 16 at
     640.
  3. **Inference, a stored embedder.** SigLIP2 on `EVAL_N`, scored against
     the stored vectors. If it moves them, it needs a re-embed, which is the
     same bar as any change to what a stored model sees.
  4. **Inference, a 20B diffusion model.** Qwen-Image-Layered (entry 128).
     Here FP8 may be what makes the model fit at all, which is a reason of a
     different kind from speed.
     **Dropped, § 14ik (2026-10-13):** it fits as GGUF Q3_K_M and is ruled
     out on its output, so nothing is left for FP8 to make fit.

  The LLM stages (llama.cpp quantisations) are a separate question and are
  not in scope.

  The rule should name the threshold: the model size or matmul share above
  which FP8 pays, whether it ever pays for training at our batch sizes, and
  which stored models must stay bf16 because their vectors would move.
* **Measured, workloads 1-2 (EoMT-DINOv3-L at 640, `probes/eomt_gate.py`,
  2026-10-06).** Inference, layers compiled, batch 8: bf16 32.9 img/s,
  FP8 (row-wise dynamic) 35.9, so **+9%**, both at GPU 100%, peak 3.4 vs
  3.5 GiB. FP8's cut against bf16 on 64 held real images (COCO head): union
  IoU median 0.9956, min 0.000 (one image's cut flipped), and kept 94
  queries vs 93. Compile alone against eager agrees at a median of 0.9992,
  min 0.985. Training, batch 2 with checkpointing, compiled: bf16 **0.48**
  s/step at 9.5 GiB, FP8 **0.54** at 10.1 GiB, so FP8 is **12% slower**
  (eager: 0.54 vs 0.76). **That 12% was an artifact**, re-measured below:
  the arms ran one after another in one process, and a compiled model's
  memory is not handed back when it is dropped. FP8 *inference* on the trained EoMT tree
  checkpoint (`objects_m2f.py --load=... --eomt --fp8`; the PerRow kernel
  asserts bf16 weights, so the layers are cast before `quantize_`) ran at
  **37 img/s against bf16's 31** at batch 16 (+19%, GPU 95% against 99%).
  Quality matched bf16 on every yardstick:
  * held cards: 162/241 against 161 (fair 73 against 72);
  * joins: 9/16 against 10;
  * text as object: 43/87 against 42;
  * composites: 395/500 against 399;
  * real union IoU: 0.912 against 0.910;
  * parent: 0.570 against 0.572.

  The bound is ±4/500 on composites and ±1 card on held, a quarter of the
  3-card spread between cards runs. This is not a TOST, because the bf16
  per-card dump was overwritten by the FP8 eval. **Rule so far: FP8 for
  inference of a big ViT encoder (+9-19%), bf16 for training.** Workload 3
  (2026-10-13, § 14il): SigLIP2 compiled is +37% in FP8 and its vectors
  move - family top-1 -0.0110 [-0.0173, -0.0050] against the stored fp16 -
  so a stored embedder stays in its dtype. Workload 4 was dropped. Closed;
  the rule is in CLAUDE.md.
* **Re-measured, one arm per process (`probes/fp8_sweep.py`,
  2026-10-06).** The raw GEMM is not the limit: `torch._scaled_mm` runs
  99-118 TFLOPS against bf16's 51-60 at every ViT-L shape from M = 3,616
  (batch 2) to 28,928, so **1.9-2.1x at batch 2 already**. The step at
  batch 2, checkpointed and compiled, GPU 98-100% in every arm:

  | arm | AdamW | fused AdamW | encoder only (no matched loss) | peak |
  |---|---|---|---|---|
  | bf16 | 0.47 s | 0.44 s | 0.37 s | 9.2 GiB |
  | FP8 tensorwise | 0.44 s | 0.44 s | **0.34 s** | 9.2 GiB |
  | FP8 rowwise | 0.54 s | 0.54 s | 0.44 s | 9.2 GiB |

  So tensorwise FP8 ties bf16 on the trainer's step and is 9% faster on the
  encoder's own forward and backward. The 2x GEMM is diluted by everything
  that stays in bf16 or fp32: attention, norms, GELU, the casts, the
  checkpoint's recompute, the matched loss (0.07-0.10 s), and AdamW over
  fp32 master weights. Rowwise is 20% slower. **FP8 frees no memory**:
  peak is 9.2 GiB in all three, and **every arm runs out of the card at
  batch 4**, because the weights stay fp32 masters and the saved
  activations stay bf16. The card is also already at 98-100% at batch 2,
  and bf16's GEMM gains only 52 -> 58 TFLOPS from batch 2 to 16, so a
  bigger batch would buy about 10% on the GEMMs, not a step change. What
  would buy the batch is the ~4.8 GB of fp32 weights, gradients and Adam
  state: 8-bit Adam, or freezing the bottom blocks that LLRD 0.8 already
  holds near lr 0. **Rule unchanged in practice: FP8 for inference, bf16
  for training. It no longer rests on "batch 2 is too small".**
* **Code ready** — partial: `probes/eomt_gate.py`, `objects_m2f.py --fp8`. `torchao` is added as a dependency (`uv add
  torchao`; check that its version matches torch 2.14 and supports sm_89
  float8). The trainers, `val_cards`, `pad bench embed` and
  `models/backbones.py` exist.
* **Time** — ~3h of work, and ~2h of card with the pipeline stopped (four
  workloads × two arms, mostly the 2k-step training pairs).
