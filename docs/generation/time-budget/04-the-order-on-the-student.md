# The order on the student

previous: [What it changes](03-what-it-changes.md) · part of [What a 10-minute budget per image changes, and what it
does not (2026-10-26)](../time-budget.md) · next: [§ A measured on w3 (2026-10-26)](05-a-measured-on-w3-2026-10-26.md)

1. **When w3 lands** (2-3 h of card, no training):
   * Time one image.
   * Run the § A sweep on w3_r: steps, CFG, Restart, and the two-stage size draw on scene128, all paired against
     w3 at 50 steps with the palette finish.
   * Keep the cheapest setting on the flat part of each curve as the deploy path, within about 1 minute per image.
2. **The gate before Iris KD is built** (CLAUDE.md: a kill-gate is measured on a sample first).
   * Iris draws to τ, and the student finishes. The student's native x_t is avg_pool of Iris's display x_t at
     equal SNR (current-recipe.md).
   * If the hybrid at τ ≈ 0.6 does not move KID toward Iris's, KD at high t will not either, and the gap is in the
     low-t half.
3. **Iris KD at high t, as a high-t expert** fine-tuned from w3, with the low-t half kept as w3. Benched through
   `HI+LO@TAU`.
4. **The noisy-x_t discriminator**: DG/DiffRS at draw time, then the SiDA-style term.
5. **The corpus.** PixelDiT2 grounding rides along with the next from-scratch run.
6. **Search** with a disjoint judge, as the finisher.

**Not on the list:** a bigger student (§ 2 above), and further DDO rounds on Iris (past-ddo.md).
