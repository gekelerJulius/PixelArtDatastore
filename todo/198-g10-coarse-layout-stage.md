# 198. G10's layout from a coarse first stage

Context: [coarse-to-fine.md](../docs/generation/palette-index/coarse-to-fine.md), the 2026-11-12 review of G10f,
point 1's alternatives. Order (owner, 2026-11-12): after REG (`REG=1`, queue14) if that holds at FD32 ~40, before
todo/197.

* **Status quo** - G10f learns global layout on 1,024 tokens of 2 px cells from scratch, ~0.43M windows by 130 min,
  and its EMA FD32 held at 40.3-40.5 across two evals (steps 24k, 30k) while held-out CE crept down.
* **Improvement** - a cascade: a small model draws the window's coarse map (e.g. 16x16 cells of 16 px, each its
  dominant slot) where 256 tokens make global structure cheap to learn, and G10 fills detail conditioned on it
  (trained on real coarse maps, drawn from the coarse model's). Yardstick: G10 conditioned on real coarse maps first
  (the ceiling: FD32, dino_auc, recall), then on drawn ones, against REG's run at equal train time.
* **Kill-gate, free** - `g10e_flow`'s `finish` line (every eval from queue14 on) starts from the real window noised
  to t 0.5, which hands the model more layout than a 16x16 coarse map would. If `finish` is not well past `suite`
  (EMA FD32 gap under ~5), a perfect coarse stage cannot buy more than that, and this entry is dead.
* **Code ready** - no. The coarse map is a pooling of the existing 2 px maps; G10's input takes it as extra channels
  (warm-start with zero columns, as `WARM` already does for the self-condition).
* **Time** - ~1 h of code; the conditioned G10 warm-starts from G10f; the coarse model is a fraction of G10's
  per-step cost at a quarter of its tokens.

**Review 2026-11-13 (owner: later, after the fine model stops being the tell).** The ceiling half is built and
measured: `COARSE=1` (`CPX` the block) is G10j (16 px) and G10l (4 px). It moved the problem rather than shrinking it.
A 4 px map fixes 84% of the inside cells (`scratchpad/coarse_leak.py`: a == block mode 0.838), and G10l's suite still
read EMA named_auc 0.76 at step 11.3k, so the fine model's own 16% are the tell. Also, the suite gives G10l the *real*
map of the very scenes it is scored on, so it measures a reconstruction. Three things are left for when this is picked
up:
* score only on maps a coarse model drew;
* train with conditioning augmentation on the map (Ho et al. 2021, cascaded diffusion), so drawn maps are not
  out of distribution;
* `CTIE=1` for the map's tie-breaking (built, off).

VAR's next-scale prediction (Tian et al. 2024) is the version where every scale is drawn.
