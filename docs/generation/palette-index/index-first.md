# Index first, palette after: the drawing order (2026-11-10)

Part of [the native palette-index model](../palette-index.md).

**Idea (owner, 2026-11-10).** The model first assigns each pixel a palette-blind token, for the whole image or a part
of it, without knowing the colours. Then the palette is chosen, conditioned on what is drawn. Two variants:
* **palette at the end:** draw the whole map, pick the palette, fill in. Two independent models, each benched alone.
  The first to test.
* **palette first** (owner, 2026-11-10): G1 picks a palette from the caption alone, so nothing forces drawing
  first. Give the model the palette before it draws. Encoding: each of the 64 tokens is one input token, (present,
  Oklab L, a, b) through an MLP plus a learned id, not text; the [vocabulary](palette-vocabulary.md) is the discrete
  alternative. Trained on each row's own palette, drawn with the caption donor's. **G2p**, below.
* **palette mid-way:** draw part of the map, pick the palette, then finish the drawing knowing it. Only worth it if
  the palette should change the drawing, e.g. where an accent colour sits. Test after the end variant passes.

**Why the data supports it.** A real index map with a borrowed palette is near parity (oracle DINO 0.597, SigLIP
0.489), so the map is the hard part and the palette is solvable. The tokens keep lightness, so the model draws a
value sketch: shading, highlights and outlines without hue ([tokens](tokens.md)).

**Free supervision.** The 54k recolour families are one map under several palettes. In training, every member is
the same target with a different palette. For the palette model, they are several right answers to one drawing.

**G2, the texture gate** (`scratchpad/g2_index.py`, out `scratchpad/g2/`). A 6.9M MaskGIT over 64 tokens:
* the network: a conv stem at full resolution, 6 transformer blocks at 1/4 with the caption (SigLIP2 text) as a
  token, a U-shaped conv decoder;
* the data: 1 h on 128 crops of the 50,920 scenes Iris trained on (`data_128_512_4.pkl`, the bench's reals out),
  with flips and right-angle turns;
* the draw: 8 and 32 rounds, CFG 1 and 3, coloured with the matching real's own palette so only the drawing is
  judged;
* the scoring: DINO C2ST and named stats against real 128 crops, with Iris s25h's crops given the same
  tokenise-and-refill as the reference.

Pass: DINO and the texture stats (edge, isolated, run_px) well under Iris's on that footing.

**Correction (2026-11-11 05:25): the conditioning was misaligned in training.** `g2_index.crops` drew each crop from a
random member of the batch's rows, so crop k was not row k. Every caption (G2, g3a, g3b) and every retrieved reference
(G4) was paired with another image's crop, and the models learned to ignore them. "The caption is ignored" and the zero
caption gaps are that bug, not a finding. The texture results (DINO 1.000, blobs or speckle) do not depend on it. Fixed
in `crops`; g3a is retrained, G4 is open again.

**Result (2026-11-11): failed.** 19,667 steps in 60 min, held-out masked CE 0.90. Every arm scores DINO 1.000 (Iris
on the same footing: 0.895). The draws are camouflage at 8 rounds (edge 0.234, run_px 4.0) and flat blobs at 32
(edge 0.041, run_px 19.9). `scratchpad/g2_diag.py` and `g2_diag2.py` (8 prompts) separate the sampler from the model:
* **The caption is ignored:** CE on half-masked bench reals is 0.336 with the caption and 0.336 with the null one.
* **More rounds collapse:** 128 and 512 confidence-ordered rounds give one flat colour.
* **Random order** at temperature 1 gives noisy texture with no layout, so the order is not the cause.
* **Inpainting** the bottom half of a real continues its large shapes, flat.

The model learned which tokens sit next to which and nothing global. Crops are 128 of scenes with median size 192x240,
rotated and flipped, so a whole-scene caption says little about any one crop, and the local CE never needs it.
That is the student-from-scratch result again (content needs a source). G2p and G2s were held, since both build on
this model; G4 (a retrieved real's map as the layout) runs.

**G2p** (`PAL=1`, out `scratchpad/g2p/`): G2's model and budget, with the palette as 64 input tokens. Arms: the
palette of the real (an oracle, beside G2's own-palette arms) and the caption donor's (`_cap`, the honest pipeline).
Compared on one footing with G2 coloured after drawing by the same donor (`g2_*_cap`) and by the donor re-ranked on
the drawn map (`g2_*_val`). That is three orders, palette first / after by caption / after by drawing + caption, on
one bench. **Held** (2026-11-11): G2 draws no structure, so every order would read DINO 1.000.

**Known risks:**
* masked decoding speckles at few rounds (§ 14jp);
* a model with no structural knowledge only adds texture under adversarial pressure (§ 14km). G2 trains on CE alone
  for that reason.
