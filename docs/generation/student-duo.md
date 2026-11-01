# Student DUO: Iris's working adversarial recipe on the 97M student

2026-11-01. The target is Iris DUO hour 18 (`scratchpad/iris_scene_k2_duo/h18_last.pt`,
benched `s128_duo_18h_twin3`: pixel_ens 0.695, siglip 0.607, kid 0.009, named
0.726, R@1 0.733 on scene128). Iris was stopped there. The question is how
small, how few steps and how many generator updates can still reach it.

The first run errs on the side of fast. Any part that fails is then ablated
back towards Iris's choice, one at a time.

## What differs from Iris DUO, and the ablation each implies

| | Iris DUO h18 | Student DUO (moonshot) | Ablation if it fails |
|---|---|---|---|
| Trained weights | LoRA on 3B (106M), int8 base | full 97M student (w3, step 416,954) | none: this is the point |
| Optimiser, LR | AdamW 1e-4 | Muon 1e-4 + flow loss on the reals | LR 3e-5 |
| Rollout | DPM++ 25 steps from noise | guided Euler, `DUO_STEPS=8` from noise | 16, 25 |
| Grad through rollout | 2 kept steps | 1 kept step (`unroll`) | 2 |
| Guidance | CFG 3 + style 6 | CFG 3 (`ADV_CFG`) | none: the student has no style branch |
| Palette | in-solver `pal` | k-means snap to `ps.budget(caption)` after the draw | none: the deploy finish follows either way |
| Finish | Potts, chroma, twins, straight-through | same, straight-through | n/a |
| Fakes per G step | 1 | up to 4 (`DUO_TOKENS`) | 1 |
| G cadence | every 2nd step | every step | every 2nd |
| Critics | SigLIP2 heads (8, 16, 24) + resnet18 Up4 pixel, R1 0.1 | same modules and LRs | n/a |
| Controller | DUO_ACC (0.6, 0.8), replay 512, adaptive weight | same | n/a |
| Critic reals | random train rows | replay of the batch's own reals, snapped to 64 colours | n/a |
| Extra terms | W_TXT 0.3, W_NEAR 0.3 (W_MAT off after h19) | none | W_TXT if text regresses |
| Critic warm-up | — | 200 critic-only steps (`DUO_DWARM`) | n/a |
| Data | scene rows | corpus, `MIN_SIDE=128` (~64k rows) | n/a |

Bench: `STEPS=8 FINISH=1 probes/student_swap.py`, then `bench.py` on scene128
with `--diff` against w3 and against `s128_duo_18h_twin3`.

## Runs

* Smoke (`duo_smoke`): the first launch died on the compiled backward's
  donated buffers, because each adversarial term backs through with
  `retain_graph` to weigh its own norm. `donated_buffer=False` fixed it.
