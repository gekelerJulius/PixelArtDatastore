# Borrowed palettes: take the colours of a near real (2026-11-10)

Part of [the native palette-index model](../palette-index.md).

**Idea (owner, 2026-11-10).** The index model draws without colours. The palette is copied from one of the 12 reals
nearest in emb_image's colour subspace (the 16 SVD axes of within-recolour-family residuals, § 14ed,
`probes/colour_axes.py`), each colour mapped to the nearest donor colour in Oklab.

**The oracle run** (`scratchpad/palette_borrow.py`, scene128's 128 reals recoloured, donors 25,256 gated live):

| arm | pixel | SigLIP | KID | named | DINO C2ST |
|---|---|---|---|---|---|
| colour-subspace neighbour | 0.505 | 0.489 | 0.011 | 0.799 | 0.597 [0.528, 0.667] |
| random donor (null) | 0.548 | 0.709 | 0.028 | | 0.732 |

A real drawing with a well-chosen borrowed palette is near parity on every critic, and the choice is worth 0.22
SigLIP. **But the neighbour was found from the real's own colour embedding, which a generator does not have.** This
is a ceiling, not a recipe.

**G1, without the oracle** (`scratchpad/g1_palette.py`, log `scratchpad/iris_palsample/g1.log`). Reals tokenised
([tokens](tokens.md)), then:
* `own`: each token takes its own colour. Measures what tokenising costs.
* `cap`: a random one of the 12 nearest reals by prompt (Qwen3 emb_text of the bench prompt against the ~150k gated
  rows that have a text vector). The todo/192 baseline, which held-out completion put at 0.1036.
* `val`: inside the caption's top 200, the 12 whose token areas best match the drawn map. The palette is chosen
  from what is already drawn, which is the point of drawing first.

Result (2026-11-10, donor pool 311,545; bench columns pixel / SigLIP / KID / named):

| arm | pixel | SigLIP | KID | named | DINO C2ST |
|---|---|---|---|---|---|
| `own` (tokenise, refill with own colours) | 0.408 | 0.099 | 0.001 | 0.586 | 0.042 |
| `cap` (caption neighbour) | 0.602 | 0.469 | 0.009 | 0.749 | 0.582 [0.511, 0.654] |
| `val` (caption top 200, re-ranked by drawn-map token areas) | 0.583 | 0.456 | 0.009 | 0.697 | 0.578 [0.507, 0.645] |
| oracle, for reference | 0.505 | 0.489 | 0.011 | 0.799 | 0.597 [0.528, 0.667] |

**G1 passes.** Without the oracle, a caption-picked palette on a real map matches the oracle on SigLIP and DINO;
only the pixel critic sees it (+0.08-0.10). `own` sits far *below* 0.5 because its fakes are the bench's own reals
almost unchanged, so the tokens cost nothing measurable. `val` beats `cap` a little on pixel and named stats, inside
the noise on the rest. **Choosing the palette after the drawing is not the gap; drawing the map is.** The
[palette vocabulary](palette-vocabulary.md)'s trigger did not fire; it stays as the route to the last 0.08 pixel.

**Variants not yet run:**
* Re-rank by the drawn map's image features (DINO or SigLIP of the map rendered in grey) instead of token areas.
* The prompt's colour words ("dominated by white, light blue, orange") as a hard filter on donors.
* Several donors merged per band, for a drawing that uses more slots than any single donor has.
