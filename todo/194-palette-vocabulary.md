# 194. Palette vocabulary: real colours as tokens, picked slot by slot

Detail: [docs/generation/palette-index/palette-vocabulary.md](../docs/generation/palette-index/palette-vocabulary.md).

* **Status quo** - `palette_ar` regresses colours as a mixture in Oklab and plateaued at matched distance 0.187,
  1.8x the caption neighbour's 0.1036 (192). It blends where it should commit.
* **Improvement** - a k-means vocabulary of 1,024 / 4,096 real colours (or hue-shifted ramps), and a model that
  picks one entry per used (band, slot) of a drawn token map, by area, from caption + map statistics (owner,
  2026-11-10). Yardstick: held-out matched distance under 0.1036, then the bench through `tok.fill` against G1's
  `cap` / `val` arms.
* **Code ready** - none. Gate first, on CPU: snap scene128's reals to each vocabulary and bench; if snapping alone
  moves DINO or SigLIP, the vocabulary is too coarse.
* **Time** - gate 10 min CPU; the model ~2 h of work and under 1 h of card. **193's G1 passed (caption donor re-ranked
  by the drawn map: DINO 0.578, SigLIP 0.456, pixel 0.583 vs the oracle's 0.505), so this waits for a drawn map near
  parity and goes after the last pixel gap.**
