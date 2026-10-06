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

  The LLM stages (llama.cpp quantisations) are a separate question and are
  not in scope.

  The rule should name the threshold: the model size or matmul share above
  which FP8 pays, whether it ever pays for training at our batch sizes, and
  which stored models must stay bf16 because their vectors would move.
* **Code ready** — no. `torchao` is added as a dependency (`uv add
  torchao`; check that its version matches torch 2.14 and supports sm_89
  float8). The trainers, `val_cards`, `pad bench embed` and
  `models/backbones.py` exist.
* **Time** — ~3h of work, and ~2h of card with the pipeline stopped (four
  workloads × two arms, mostly the 2k-step training pairs).
