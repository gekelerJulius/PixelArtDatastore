## 174. The small student: shape C, distilled from Iris, then the corpus

* **Status quo** - Iris-3B + the scene LoRA (`iris_scene_k2_tmu1`) is the
  best generator: pixel AUC 0.69, SigLIP 0.92, recall 0.61 on `scene128`.
  It costs 70-105x the student per native pixel (§ 14kc). Shape C (94M, patch-8 + DeCo pixel
  decoder, per-token Qwen3-Embedding text, TREAD, Muon;
  [student-architecture](../docs/generation/student-architecture.md)) is
  coded in `probes/student.py`. Its first real-data run, `student/all_kd`, is
  the no-KD baseline.
* **Improvement** - a small model that beats Iris tmu1 on `BENCH=scratchpad/scene128
  probes/bench.py`: pixel and SigLIP AUC lower, recall not lower. The arms,
  each a run of `student.py` scored the same way:
  - text tokens against pooled, which is kill-gate 4 (`chain_checks2`);
  - A against C at equal wall-clock, plus REPA (`chain_gate2`; the
    target is DINOv3-B, § 14kd);
  - Iris high-t KD against `all_kd` (`chain_kd2`; w from `iris_teacher`,
    current-recipe.md);
  - the corpus pretrain (`DATA=corpus`), then DMD2 + GAN.
* **Code ready** - yes for every arm above except DMD2. The corpus decode is
  building on CPU (`student/corpus`, ~23 parts at ~30 min each).
* **Time** - ~1 h of card per arm, five arms queued; the corpus pretrain is
  days of card.
