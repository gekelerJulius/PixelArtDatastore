## 174. The small student: shape C, distilled from Iris, then the corpus

* **Status quo** - Iris-3B + the scene LoRA (`iris_scene_k2_tmu1`) is the
  best generator: pixel AUC 0.69, SigLIP 0.92, recall 0.61 on `scene128`.
  It costs 70-105x the student per native pixel (§ 14kc). Shape C (97M, patch-8 + DeCo pixel
  decoder, per-token Qwen3-Embedding text, TREAD, Muon, REPA on DINOv3-B;
  [student-architecture](../docs/generation/student-architecture.md)) is
  pretraining on the 1.36M-row corpus. Its best release so far is a 5,400 s WSD cooldown off the 15 h trunk with
  the pref mix: pixel_ens 0.683 on `scene128` and 0.640 on `pref128`, SigLIP still 0.998-1.000
  ([student-recipe-review](../docs/generation/student-recipe-review.md), the 15 h regression section).
* **Improvement** - a small model that beats Iris tmu1 on `BENCH=scratchpad/scene128
  probes/bench.py`: pixel and SigLIP AUC lower, recall not lower. The recipe is fixed: a constant-LR trunk,
  and every 6 h of train time a pref-mix cooldown branch as the release (`scratchpad/chain_cycle.sh`,
  `scratchpad/release.env`). Each release is benched paired against the last (`rel<h>_r` against `cool_r`), and
  a stalled trend is the cue for the next lever: DMD2 + GAN, or Iris KD at high t.
* **Code ready** - yes for the trunk and releases. DMD2 is not written.
* **Time** - 7.5 h of card per release cycle, five cycles queued to 45 h of train time (2026-10-25).
