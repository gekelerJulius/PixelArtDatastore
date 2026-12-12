# A pretrained layout stage: SANA-0.6B untuned, finished by w3 (2026-10-27)

previous: [The gradient noise scale (2026-10-27): the layout is learned at 1% signal per
step](10-the-gradient-noise-scale-2026-10-27-the-layout-is.md) · part of [What a 10-minute budget per image changes, and
what it does not (2026-10-26)](../time-budget.md)

Neither Iris targets nor double depth put objects into the student, which has only seen 1.36M pixel-art images.
`probes/layout_gate.py` asks whether a small model pretrained on general images can lay out instead. SANA-0.6B at
512 px (DC-AE f32, Gemma-2-2B text) draws each scene128 prompt untuned, at 20 steps and CFG 4.5, in **0.70 s**. w3
renoises the draw to T_START and finishes it, through student_swap.py's START path (`scratchpad/layout_gate.sh`).

| | pixel | siglip | KID | recall | R@1 |
|---|---|---|---|---|---|
| w3_r (student alone) | 0.631 | 0.996 | 0.172 | 0.173 | 0.484 |
| hyb0.6 (Iris to t 0.6, w3 finishes) | 0.661 | 0.961 | 0.049 | 0.605 | 0.906 |
| sana0.6 (SANA to t 0.6, w3 finishes) | 0.854 | 0.985 | 0.082 | 0.530 | 0.914 |
| sana0.8 | 0.756 | 0.989 | 0.102 | 0.327 | 0.875 |

As paired diffs against w3_r, sana0.6 is KID **-0.091 [-0.109, -0.075]** and R@1 **+0.430 [+0.336, +0.523]**. Against
hyb0.6, R@1 ties (+0.008 [-0.039, +0.055]) and KID is +0.033 [+0.024, +0.042].

* **The layout is there, untuned, at a fifteenth of Iris's parameters.** SANA's prompt following on scene128
  matches Iris's, and it takes 0.70 s.
* **What the pixel critic finds is SANA's look.** At t 0.6 the composition and its tones survive the finish, and
  SANA's stock "pixel art" is a muddy dark texture with more detail than the corpus draws. That puts pixel AUC at
  0.854 against 0.631. Finishing from t 0.8 keeps less of it (0.756), but also keeps less layout (R@1 0.875, KID
  0.102). This is a style gap, which fine-tuning closes and a finish cannot. `probes/sana_ft.py` is a LoRA of SANA on
  the corpus, on an integer NEAREST canvas that the draw shares (`sana_ft.canvas`).

### The LoRA over its first two hours (`scratchpad/sanaft_gate.sh`)

Each checkpoint is benched raw, finished by w3 from t 0.6 and 0.8, and each of those again through student_pal's
palette finish (Oklab k-means at the prompt's colour budget, Potts 0.024).

| arm | pixel | siglip | KID | recall | R@1 |
|---|---|---|---|---|---|
| ft1053 (30 min) raw | | | 0.284 | | 0.883 |
| ft1053 + w3 from 0.6 | 0.816 | | 0.134 | | 0.836 |
| ft1053 + w3 0.6 + palette | 0.654 | | 0.123 | | 0.852 |
| ft4275 (2 h) raw | 0.867 | 1.000 | 0.248 | 0.445 | 0.898 |
| ft4275 + w3 from 0.6 | 0.797 | 0.992 | 0.118 | 0.426 | 0.891 |
| ft4275 + w3 0.6 + palette | **0.620** | 0.988 | **0.105** | 0.390 | **0.891** |
| ft4275 + w3 0.8 + palette | **0.564** | 0.992 | 0.130 | 0.258 | 0.852 |
| ft8615 (4 h) raw | 0.872 | 0.999 | 0.248 | 0.425 | 0.883 |
| ft8615 + w3 from 0.6 | 0.795 | 0.986 | 0.114 | 0.423 | 0.883 |
| ft8615 + w3 0.6 + palette | **0.553** | 0.984 | **0.102** | 0.400 | 0.875 |
| ft8615 + w3 0.8 + palette | **0.491** | 0.991 | 0.127 | 0.281 | 0.828 |
| untuned sana0.6 + palette | 0.852 | | | | |

* **The tuning is what lets the palette finish work.** Untuned SANA through the same finish stays at 0.852; at 30
  min of LoRA it is 0.654. A draw has to sit near a palette before snapping it to one stops reading as a filter.
* **Every column still moves the right way at 2 h.** ft4275's 0.6 + palette against ft1053's is KID -0.019 [-0.029,
  -0.008], R@1 +0.039 [-0.008, +0.094], pixel -0.047 [-0.101, +0.005]. The LoRA keeps training.
* **At 4 h the gain is in the pixel critic, now under the finish's own floor.** ft8615's 0.6 + palette is 0.553
  against ft4275's 0.620, and its 0.8 + palette 0.491 - both under 0.571, what the same finish scores on the
  reals themselves (paradigm.md gate 1). KID 0.105 → 0.102 and R@1 0.891 → 0.875 are inside noise; held-out flow
  loss is still falling (0.7175 at 2 h, 0.7158 at 4 h), so training continues.
* **0.6 + palette is the first arm inside two of the three yardsticks** (pixel ≤ 0.70, R@1 ≥ 0.85). Its KID is
  0.105 against the 0.08 bar, and against Iris's hybrid + palette (hyb0.6_pal 0.735 / 0.054 / 0.883) it is better
  on pixel and ties on R@1. SigLIP still separates every arm at 0.99, Iris's own draws included (0.87).
