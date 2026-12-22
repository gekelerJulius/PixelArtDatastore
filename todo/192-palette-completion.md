# 192. Palette completion: given some of a palette's colours, predict the rest

Part of [the palette-index overview](../docs/generation/palette-index.md); 194 is the discrete alternative.

* **Status quo** - a palette comes either from the drawing (k-means / `PALFIT` on the draft, then the snap) or
  zero-shot from the caption (`iris_palsample.pal_head`: caption vector -> 128 ordered slots, `GIVEN=head`). Nothing
  has learned how a palette's colours relate to each other: the head predicts every slot from text, so nothing stops
  it spending three slots on near-identical darks. 157's native model (an index into a palette per pixel) needs a
  palette before it draws, so for that model the palette is an input it cannot do without.
* **Improvement** - a small set model over colour tokens (owner, 2026-11-09). From a real palette of n colours, keep a
  random k < n (k = 0 is the zero-shot case) plus the caption, and predict the n - k missing ones. The model has to
  learn complementarity: if a near-black is already given, a second one is rarely what is missing. A masked-set
  objective, as BERT and MaskGIT mask tokens, with a matching loss in OKLab (Hungarian or Chamfer: a palette has no
  order). At draw time the same model serves a palette from nothing, a palette grown from a user's two or three
  colours, and a repair that drops one colour of a fitted palette and asks for its replacement. **Yardstick:** on
  held-out gated palettes, the matched OKLab distance of the predicted missing colours to the true ones per k,
  against (a) `pal_head` zero-shot, (b) the palette of the caption's nearest `emb_text` neighbour, and (c) k-means
  over the given colours' SigLIP neighbours' pixels. Then the one that counts: scene128 / sprite bench with
  `GIVEN=` this model against `PALFIT=resid`, raw and finished.
* **Code ready** - no. The parts exist: native-grid palettes (`pixels` stats, `gen.palette`), the caption vectors
  `pal_head` reads, and the bench's `GIVEN` arm.
* **Time** - a few hours to write. Training is small, on the CPU cores or minutes of card. The scene128 check is
  ~20 min of card.

**2026-11-10, `probes/palette_ar.py` at 3 h (step 14,757, held-out NLL -4.81 and still falling).** On the 4,000
held-out rows the autoregressive mixture draws palettes of the right shape but over-wide chroma: whole-palette
chroma 0.0828 against the true 0.0789, near-duplicates 0.078 | 0.080, L range 0.784 | 0.795, 13.6% of drawn colours
out of sRGB. The sampler cannot fix it (`probes/palette_temp.py`): T 0.7 brings chroma to 0.0787 and makes the
palettes samey (near-duplicates 0.127, L range 0.724), and projecting into gamut at T 1 lands where T 0.9 does
(chroma 0.0812, near-dup 0.086, L range 0.758). The eval now samples at T 1 with the projection, as a drawing shows
a colour. Matched distance at T 1 is 0.1955 against the caption's nearest neighbour's palette's 0.1036 (which picks
its best n - k by rectangular matching, so flatters itself); the caption buys plausibility 0.0831 against another
caption's 0.0901.

**2026-11-10, the 6 h cap (step 33,059; best.pt is the 5.52 h eval, held-out NLL -4.997).** NLL kept falling,
-4.81 at 3 h to -5.00, and bought nothing a drawing shows: matched distance over every k sat at 0.184-0.188 for
every eval from 3.5 h on (0.1870 at the end), against the caption neighbour's palette's 0.1036. Whole-palette chroma
ended 0.0811 against the true 0.0789, plausibility 0.0792 against the neighbour's 0.0762 and another caption's 0.0871.
More training of this model is not the next step; it is 1.8x the neighbour baseline's distance at its plateau.
