# 193. The native palette-index model: gates G1, G2, G4

Overview and every idea's detail: [docs/generation/palette-index.md](../docs/generation/palette-index.md).

* **Status quo** - Iris's DINO C2ST sits at 0.88-0.90 and reads texture busyness, which no critic gradient has
  moved ([the wall](../docs/generation/the-wall.md)). A real index map with a borrowed palette reads DINO 0.597 /
  SigLIP 0.489, but that palette was found with an oracle (the real's own colour axes).
* **Improvement** - a small model that draws palette-blind tokens (L band x hue slot) and picks the palette after.
  Yardsticks, each against the same 128-crop footing:
  * G1: a palette picked without the oracle (caption or drawn-map neighbour) near DINO 0.6 / SigLIP 0.49;
  * G2: a 6.9M MaskGIT, 1 h, draws DINO and texture stats well under Iris's;
  * G4: the retrieved real's map as input lifts R@1 over G2 with texture held, **and novelty near the reals'**
    (share at cos >= 0.9 near 0.383, `probes/novelty.py`).
  * G2p (owner, 2026-11-10): the palette first, as 64 Oklab input tokens, against G2 coloured after;
  * G2s (owner, 2026-11-10): G2 + policy gradient on frozen SigLIP cos and a live SigLIP critic.
* **Code ready** - `scratchpad/tok.py`, `g1_palette.py`, `g2_index.py` (prep/train/draw/score, `REF=1` is G4);
  running 2026-11-10 (`scratchpad/g1.sh`, `scratchpad/g24.sh`). Novelty is not yet in `g2_index.py score`.
  Move the scripts to `probes/` when their numbers are cited.
* **Time** - G1 CPU ~1 h; G2 and G4 1 h of card each plus a draw and a CPU score.

Before a longer run of a passing model: the speed angles in [speed.md](../docs/generation/palette-index/speed.md).

Next after a pass, in the overview's "waiting" table: 194 if G1 fails, 195 if G2 or G4 passes on texture.
