# The queue

previous: [T. A vocabulary of artists' patches](02-t-a-vocabulary-of-artists-patches.md) · part of [Many references, and
a vocabulary of artists' patches: the owner's two ideas, gated (2026-10-29)](../multiref-and-tokens.md)

1. **R1, many references in context**, after the rank gate frees the card. It goes first because R0 shows the set
   carries more of the target than any single pick, and the build reuses everything.
2. **T, seams and token size (CPU, running beside R1)**: quilting (T2) fixed the seams, structure matching (T3)
   took reals rebuilt to 0.854 and a 4x bank to 0.819; T4 (8x8 with 4x4 fallback) rebuilds deploy at 0.531 / 0.906,
   worse on SigLIP than the draws (0.869), so retrieval is closed as an output stage. T7 (learned token renderer) fails
   too: reals redrawn 0.972, deploy redrawn 0.987. With pix_render v2 and gate 2 that closes conditional renderers.
3. **M2's cloud full fine-tune**, if the rank gate says capacity binds. It needs the owner's OK to spend.
4. **T as a generator (owner, 2026-10-29: "an LLM over image patches").** A from-scratch model over patch tokens
   is VQGAN+GPT / MaskGIT, and T0 says what the tokens buy it: sequences about 3.7x shorter, and a palette, grid
   and dither that are exact by construction because the output is discrete. They do not buy composition, which
   is where the student's 100-1000x compute gap lies. So the token model should draw, not compose: **Iris lays
   out, a discrete token model renders**. It is a MaskGIT over ramp-relative 4x4 tokens plus the palette,
   conditioned on a coarse layout (a downscaled real image in training, Iris's draft at sampling). This is local
   work, which a small model learns on one card, unlike T's retrieval, which cannot invent a block that is
   missing from the bank. Its gate needs no Iris: draw reals back from their own layout at 1/4 scale, and score
   the drawings against the 0.8 SigLIP line and the pixel line. It is built after T4 and ramp tokens, which
   define the vocabulary it predicts.
