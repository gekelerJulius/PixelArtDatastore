# Tokens: absolute lightness band x hue slot (2026-11-10)

Part of [the native palette-index model](../palette-index.md). Code: `scratchpad/tok.py` (move to `probes/` when a
number it produced is cited).

**What an index means.** A k-means index or a per-image lightness rank means something different in every image:
the 7th-lightest colour is light brown in one and black in another, and the model cannot know which until it sees
the palette (owner, 2026-11-10). So a token is **(Oklab L band, hue slot)**: 16 fixed L bands, and up to 4 slots per
band ranked by area, extra colours joined to the slot nearest in (a, b). Token 0 is always near-black, whatever the
colour count. A 4-colour image uses 4 tokens, a 30-colour one many more, and no token changes its meaning.

**What it costs.** Real -> tokens -> its own colours is exact when no band holds more than 4 colours (the first
scene128 real: mean abs error 0.0). Where a band holds more, they merge to their area-weighted mean. G1's `own` arm
measures that cost on the bench.

**The palette's job, given tokens.** Lightness comes from the drawing (the band). The palette supplies hue and
chroma per used (band, slot), plus the L offset inside the band when a donor has one. `tok.fill` does this from a
donor's tokens: same (band, slot) if the donor has it, else the donor's nearest token moved to the band's centre L.

**Open:**
* 16 bands are 0.0625 L apart. A shading ramp step is often 0.05-0.1, so two shades of one ramp can share a band.
  Slots catch that only if their hues differ. Try 24 bands if `own` costs on the bench.
* A slot is "the n-th hue at this lightness". Is that what a model can learn from, or should slots be tied across
  bands (slot 1 = the same hue family at every lightness, which is what a ramp is)? A ramp-tied slot is the natural
  input to the [palette vocabulary](palette-vocabulary.md)'s ramp variant.
* Alpha: a transparent slot (todo/187) is a token of its own.
