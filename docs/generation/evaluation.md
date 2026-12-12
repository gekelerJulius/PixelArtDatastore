# Evaluation


`pad bench gen`, in the spirit of `pad/bench.py` — measure, do not guess. The
store makes metrics available here that are not available to anyone else.

| Metric | How |
|---|---|
| **Grid integrity** | round-trip the output through `clean`. Does it find a consistent `pixel_scale`, and what fraction of pixels change when snapped? This is what separates pixel art from pixel-styled, and `clean` is the only tool that measures it |
| **Palette discipline** | output `n_colors` after clean vs. the count requested in the prompt. Never exact colour equality: klein's VAE drifts every colour 2-4 levels (§ 14jn), so colour is scored within a tolerance, and every sprite row is reported by its palette's closest-shade gap |
| **Prompt adherence** | SigLIP2 cosine (generation, prompt), the space `align` already scores in |
| **Identity retention** | SigLIP2 cosine (generation, reference), **calibrated against** the cosine between two real frames of the same animation group — that gives a ceiling, not a bare number |
| **Is it pixel art** | `medium.notpix_of` on the outputs' SigLIP2 vectors, the number the gate reads (§ 14de) |
| **Dithering** | `dither.of` rate per conditioning value against the training set's at the same `pref_pred` band, a speckle share (isolated near-colour pixels in no checkerboard) and the off-palette-midpoint share ([dithering.md](dithering.md), § 14jo) |
| **Alpha correctness** | fraction of alpha values that are 0 or 255 |

Hold out whole groups. Report per-phase-checkpoint, not just final.

Every sprite row is scored for three generators on the same prompts: klein's
sprite arm with `clean` after sampling, the same with the grid snap inside
the sampler, and the from-scratch model (TODO 156, 157). The third is kept
only if it beats the better of the first two.

TODO 92 adds the set-level rows this table lacks - memorisation against the
training set's nearest neighbour, FD per resolution bucket, colour-count and
size histograms, and a blind side-by-side of two checkpoints - and is build
step 2.

## The scene suite

`probes/gen_metrics.py` (owner, 2026-11-11). DINO's C2ST AUC sat at ~0.99 for G6, G9 and G9 big, so it could not
rank them, yet the Frechet distance said G6 -> G9 had closed a third of the gap
([coarse-to-fine](palette-index/coarse-to-fine.md)). An AUC is a pass/fail test, not a progress bar, so each run
tracks graded numbers and reads the AUCs last. Everything is scored on the 128 bench reals (`scene128/real_ids.json`,
128 px centre crops, tokenised as the draws are). Every number is quoted beside the **floor**, the same metric for 128
*other* reals against the bench. The floor is what "indistinguishable" means at n = 128, and it is not 0.5 or 0.

**Cheap: every eval in a run** (`Suite.cheap`, ~20 s for 128 draws on 12 cores, less on the card):

| metric | what it reads | how to read it |
|---|---|---|
| held-out nats / flow loss | the trainer's own loss on 509 held-out crops | Likelihood, not looks. It falls smoothly, so it is the curve that says whether a run is still learning. Not comparable across model families. |
| `stat_gap` + `worst_stat` | `evaluate.Reference.gap`: per named pixel stat, (draws' median - reals') / reals' IQR; the largest absolute value | 0 is real, 1 is a full quartile range off. Names the tell (speckle shows as `isolated`, blur as `soft`/`hf`) before any critic. Below 0.25 is inside the noise. |
| `named_auc` | C2ST on the ten named stats | The same stats used jointly. Near the floor means no hand-named statistic tells draws apart. Saturates less than DINO because it sees only ten numbers. |
| `cooc_tv` | total variation between draws' and reals' histograms of neighbouring token pairs | Local structure: edges, runs, dither, which tones touch. 0 is identical, 1 disjoint. Graded and model-free. |
| `dino_fd32` | Frechet distance of DINOv2-S features in 32 PCA dims fitted on the reals | Global look and layout. **The progress bar**: it keeps falling while every AUC is pinned at 1. Has a sampling bias at n = 128, so read it against the floor and between rows. |
| `dino_margin` | C2ST mean decision value, fakes minus reals | How *confidently* a linear DINO probe separates them, which the AUC throws away. 0 at the floor. Moves with `dino_fd32`; when the two disagree, one tell dominates. |
| `cap_cos`, `cap_r1` | SigLIP2 cosine of each draw to its own caption, minus the bench reals' (0.0 is as on-caption as a real); top-1 retrieval of the caption among the 128 | Following the caption is a must. Negative `cap_cos` is a draw less on-topic than the real it stands in for; `cap_r1` is read against the reals' R@1 (printed in the header). |

**Expensive: once or twice a run** (`Suite.full`, a few minutes on the CPU, mostly the CNN). Run it at the run's
midpoint and at its best.pt:

| metric | what it reads | how to read it |
|---|---|---|
| `dino_auc` [95% CI] | logistic C2ST on DINO features, 5-fold, bootstrapped | **Pass/fail.** Saturates near 1 until a model is close, then falls fast, so a run is never stopped on it. Pass means its CI overlaps the floor's. |
| `siglip_auc` [CI] | the same on SigLIP2 vision features | Semantics and medium (SigLIP is what the medium gate reads). |
| `pixel_auc` [CI] | `gen_metrics.strong_auc`: ImageNet ConvNeXt-T fine-tuned 300 steps on the whole 128 px image at 2x NEAREST, flips and right-angle turns, ~150 s on the card | The only judge that sees raw pixels: off-palette colours, broken lines, wrong dither. Pass/fail like the others. Replaced `probes/c2st.py`'s small 32 px CNN, which was blind (below). |
| `precision`, `recall`, `density`, `coverage` | `prdc` (Naeem et al. 2020) on DINO features, k = 5 | Precision: share of draws inside the reals' manifold (fidelity). Recall/coverage: share of the reals' variety the draws reach (mode collapse shows here and in no AUC). Density can exceed 1 when draws crowd typical reals. Read against the floor. |

A draw that starts from its bench real's own coarse map (G9 "from 2/4/8 px") inherits that real's layout, so it can
land *closer* to the bench than other reals do: G6 from 2 px is FD32 7.0 against the floor's 7.9, and every paired
row's `cooc_tv` (0.05-0.09) is under the floor's 0.165 because the draw shares its real's palette. Those rows rank
models against each other. Every C2ST folds a draw together with its real: split, the critic learns "this scene is
fake" and calls its real fake, which read G6's pixel AUC as 0.34. Only a whole draw from the caption (G10, Iris) is
judged against the floor.

The criterion is every metric inside its floor's interval at once. Until then the cheap set decides whether to keep a
run going: stop when `dino_fd32`, `cooc_tv` and nats have all flattened across two evals, not on the AUC.

**First readings** (2026-11-11, `scratchpad/metrics_all.sh`, T 0.9 unless named; full table in
`scratchpad/metrics_all.log`):

| row | stat_gap | named | cooc_tv | FD32 | margin | cap_r1 | DINO AUC | SigLIP AUC | pixel AUC | P / R / cov |
|---|---|---|---|---|---|---|---|---|---|---|
| floor (other reals) | 0.11 | 0.45 | 0.165 | 7.9 | 0.3 | (0.453) | 0.52 | 0.50 | 0.47 | 0.84 / 0.83 / 0.98 |
| G9 from 2 px | 0.04 | 0.53 | 0.020 | 1.6 | 4.8 | 0.422 | 0.81 | 0.76 | 0.47 | 1.00 / 0.99 / 1.00 |
| Iris + G9 (whole draw) | 0.36 | 0.73 | 0.217 | 9.1 | 5.8 | 0.414 | 0.94 | 0.87 | 0.57 | 0.82 / 0.87 / 0.87 |
| G6 from 4 px | 0.43 | 0.69 | 0.087 | 23.5 | 10.2 | 0.125 | 1.00 | 1.00 | 0.61 | 0.98 / 0.43 / 0.97 |
| G9 from 4 px | 0.07 | 0.57 | 0.035 | 16.0 | 9.8 | 0.242 | 0.99 | 0.99 | 0.51 | 0.98 / 0.86 / 0.97 |
| G9 big from 4 px | 0.17 | 0.56 | 0.045 | 15.3 | 9.8 | 0.203 | 0.99 | 0.99 | 0.52 | 0.97 / 0.81 / 0.98 |
| G9 from 8 px | 0.12 | 0.56 | 0.053 | 31.5 | 11.4 | 0.086 | 1.00 | 1.00 | 0.49 | 0.88 / 0.28 / 0.72 |

What this says:
* **The small pixel critic was blind** (the table's pixel column is it): it read G9 from 8 px, FD32 31.5 and visibly
  garbled, at 0.49. The ConvNeXt judge that replaced it (`scratchpad/strong_check.py`) reads the floor at 0.442
  [0.374, 0.511], G9 from 8 px 0.992, from 4 px 0.994, and from 2 px 0.762 [0.699, 0.816], where the small one said
  0.47; Iris + G9 0.933 [0.901, 0.959], G10 0.997. G9 from 2 px is the best row on every judge and still not a
  pass on this one.
* **G6 -> G9 at 4 px was mostly recall**: 0.43 -> 0.86, with precision level. G6 drew a narrow set of typical
  scenes, G9 the reals' variety. Size (G9 big) moved nothing.
* **Iris + G9, the only whole draw, is closer to the reals in DINO's coarse shape (FD32 9.1, about the floor) than
  any from-4 px row, but a linear probe still finds it (0.94)**. Its tells are local and named: `run_px`, `cooc_tv`
  0.217 against 0.165, named AUC 0.73, density 0.61.

## The chain's seeds

`pad.gen.edgecol.eval` draws the 256-window bench (`scratchpad/edgecol/bench64.pt`) once per seed. Every draw repeats:
`draw.draw_a` seeds the global RNG that A's region ids come from (`nets.regfeat`). Before 2026-11-25 it did not, so a
read's first seed and every in-training eval drew unrepeatable links: one A read DINO 4.74 to 5.75 on seed 0. Reads
from before then compare only with each other, on seeds 100-300.

The seeds are split so that no seed grades what it chose:
* **Seed 0:** the in-training evals, which pick best.pt. They are a glance, not a verdict (owner 2026-11-25): one
  checkpoint to the next swings 0.3-0.6 DINO (hold1 5.35 / 6.12 / 5.99, malis3s 5.09 / 4.80 / 5.42), so a run goes
  its planned length and its last.pt is judged on seeds 100-400.
* **Seeds 100-400:** the gate reads, paired across arms. DINO 0.2 better on their mean (0.5 for a selection), with
  CLIP, struct and stat_gap no worse, is the agent's rule of thumb for a clear win, not the owner's gate: a run that
  improves keeps training, and a mixed read goes to the owner with the paired sheet (owner 2026-11-25).
* **Seeds 1000-1300:** read once, by a winner only, before it is deployed. Its lead must hold there.
