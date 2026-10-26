## 174. The small student: shape C, distilled from Iris, then the corpus

* **Status quo** - Iris-3B + the scene LoRA (`iris_scene_k2_tmu1`) is the
  best generator: pixel AUC 0.69, SigLIP 0.92, recall 0.61 on `scene128`.
  It costs 70-105x the student per native pixel (§ 14kc). Shape C (97M, patch-8 + DeCo pixel
  decoder, per-token Qwen3-Embedding text, TREAD, Muon, REPA on DINOv3-B;
  [student-architecture](../docs/generation/student-architecture.md)) is
  pretraining on the 1.36M-row corpus. Its best release so far is g15_r, a 1,800 s sqrt cooldown off the 15 h trunk with
  the pref mix: pixel_ens 0.682 raw and 0.529 through deploy's palette finish (`probes/student_pal.py`) on `scene128`, SigLIP 0.996-1.000, so SigLIP (object coherence) is the whole gap
  ([student-recipe-review](../docs/generation/student-recipe-review.md), the 1 h gate section).
* **Improvement** - a small model that beats Iris tmu1 on `BENCH=scratchpad/scene128
  probes/bench.py`: pixel AUC and SigLIP KID lower (Iris tmu1 0.06, w2_r 0.16), recall not lower. The SigLIP AUC is saturated at 0.996-1.000 for every student arm and is no longer a yardstick. The recipe is WSD-S: 3 h at the peak LR, then
  a 1,800 s sqrt pref-mix cooldown as the release, and the next cycle resumes from the release
  (`scratchpad/chain_wsds.sh`, `scratchpad/release.env`, `REWARM_S`). Each release is benched paired against the
  last and against `cool_r`. If the gate shows the trunk stalled at 2e-4, the peak steps down per cycle. A falling
  trend is the cue to go back to a constant trunk with branches, and
  a stalled trend is the cue for the next lever: DMD2 + GAN, or Iris KD at high t.
* **Code ready** - yes for the trunk and releases, and for ADT-style adversarial post-training (`ADV=1`,
  `scratchpad/chain_adv.sh`: deploy-path samples, frozen DINOv3 critic, flow loss kept). DMD2 with Iris-LoRA as the real score is `DMD=1` (`scratchpad/chain_dmd.sh`): backward-simulated deploy samples, a fake-score copy at 5 updates per generator one, the flow loss kept.
* **Time** - about 4 h of card per release cycle, ten cycles running; the gate passed the 1,800 s release (g15_r 0.682, ties `cool_r`) and showed the 2e-4 trunk stalled, so the peak is 1e-4 from cycle 2 (2026-10-25). Cycle 1 at 2e-4 (w1_r) tied on scenes (+0.029 [-0.007, +0.063]) and gained on pref128 (-0.050). Cycle 2 at 1e-4 (w2_r) tied again (-0.005 [-0.039, +0.030] vs w1_r), so the trunk has stalled on the bench (2026-10-26): the chain is paused. Autoguidance did not help (SigLIP 1.000 in every arm). 1 h of ADV off w2 at a plain weight of 0.1 collapsed the 16-step samples to stripes (pixel_ens 0.999): DINOv3's gradient is about 960x the flow loss's. A gradient-norm ratio of 0.1 (adv2) and normalised heads (adv3) still degrade to 0.92 against w2_16's 0.77, and the ADV_W=0 control is 0.80, so the frozen-DINOv3 GAN is ruled out (student-recipe-review.md). DMD2 fits (0.83 s/step). dmd1 (Iris tmu1 at CFG 3 as the real score) tied on the critics (+0.055 [-0.006, +0.116]) but oversaturated the samples and cut recall; dmd2 (DDO LoRA, CFG 1.5) tied too. **But the SigLIP AUC is saturated, and KID (`probes/semgap.py`, now a bench column) shows the trunk never stalled.** KID went 0.24 at 8 h -> 0.21 -> 0.18 -> 0.16 at w2 (-0.052 [-0.067, -0.035] vs g15_r), against Iris tmu1's 0.06 and DDO's 0.03. DMD made it worse (0.25-0.26), so DMD is closed. Queued behind dmd3 (`scratchpad/chain_next.sh`): CFG 4.5 and 6 on w2, then one cycle with `REG=1` off the w2 release (reg3_r), then the plain chain from w3, so reg3_r and w3_r are paired at equal train time (student-recipe-review.md, 2026-10-26). The finish's Potts weight is 0.024 (it ties, and it matches the reals' speckle).
