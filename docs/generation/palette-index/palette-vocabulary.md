# A palette vocabulary: real colours as tokens, picked slot by slot (2026-11-10)

Part of [the native palette-index model](../palette-index.md). **Not yet tested.** Run it if G1's non-oracle donors
fall well short of the oracle ([borrowed palettes](borrowed-palettes.md)).

**Idea (owner, 2026-11-10).** Build a vocabulary of colours from the reals, and let the palette model choose from it
auto-regressively instead of regressing a colour.

**Why it might beat what was tried.** `palette_ar` predicted each colour as a Gaussian mixture in Oklab and plateaued
at matched distance 0.187, 1.8x the caption neighbour's 0.1036, with chroma too wide (0.0811 vs 0.0789): it blends
plausible colours instead of committing to one (todo/192). A softmax over a vocabulary commits, and every answer is
a colour an artist used. That is the same argument that makes the index map discrete.

**Shape that fits drawing first:**
* Not a free sequence: once the token map is drawn, the model picks one vocabulary entry per used (band, slot).
  Inputs: the caption, the map's statistics (area per token, adjacency between tokens), and the picks so far. AR
  order: by area, so the big regions set the palette's key and the accents follow.
* Vocabulary: k-means of gated reals' colours in Oklab, 1,024 and 4,096 entries.
* **Ramp variant:** entries are short hue-shifted L ramps (3-5 colours), which is how pixel-art palettes are built.
  One pick colours a whole slot family across bands. Needs ramp-tied slots ([tokens](tokens.md), open questions).

**Gate first (CPU, ~10 min):** snap the scene128 reals' colours to each vocabulary and bench them. If snapping alone
moves DINO or SigLIP off the reals, the vocabulary is too coarse before any model is trained.

**Yardstick:** held-out matched distance against the caption neighbour's 0.1036 (`probes/palette_complete.py`'s
eval), then the bench through `tok.fill` on G1's maps, against G1's `cap` / `val` arms.
