# Hour 3's failure modes, and which ones get their own term (2026-10-30)

previous: [The colour term off, an orphan term on (2026-10-30)](16-the-colour-term-off-an-orphan-term-on-2026-10-30.md)
· part of [Past DDO: what the critics read, what the literature adds, and the next steps per outcome](../past-ddo.md) ·
next: [The one way parity can lie: critics too small to hold every tell
(2026-10-30)](18-the-one-way-parity-can-lie-critics-too-small-to-ho.md)

Eight random hour-3 bench draws (`s128_duo_3h_retr_c3s6`, seed 7: #12 #14 #18 #24 #38 #82 #93 #101), read by eye.
All sit on a true grid with hard edges; #93, #101 and #38 would pass in the dataset. Per bench statistic, fakes
against scene128's reals (AUC above 0.5 = fakes higher; any one statistic is weak, the ten together 0.837):

| statistic | AUC | fakes p50 | reals p50 |
|---|---|---|---|
| ordered dither (`style`) | **0.316** | 0.0010 | 0.0039 |
| luminance range | 0.596 | 0.860 | 0.790 |
| edge share | 0.579 | 0.173 | 0.130 |
| isolated pixels | 0.541 | 0.040 | 0.031 |
| run length | 0.437 | 4.32 | 5.32 |
| colours (log) | 0.461 | 52 | 34 |

Split per image, orphans are two things: lone speckle (p50 0.031 against the reals' 0.018) and checkerboard dither
(an orphan matching 2+ diagonals, 0.005 against 0.008). The fakes have too much of the first and too little of the
second, so the orphan term now skips dither-shaped pixels in both its count and its pull (live from hour 5): pulling
every orphan would have cut the dither to fix the speckle.

What is left, and why each one waits for the critics rather than getting a term. The owner's argument: once the
critics fall under 0.8, they have to find new tells, and these are the candidates.

* **Ghost contours**: faint 1 px wavy outlines inside smooth skies (#93, #24, #18). Local texture inside a 64 px
  crop, so the pixel critic can see it, and it is part of the edge-share and luminance-range excess above. No term;
  if it is still visible once the speckle is gone, it gets `pix_orphan_sense.py`'s test (does the critic flag it,
  does its gradient point at the fix) before it gets a loss.
* **Incoherent objects**: a weapon floating beside its owner (#82), a scribbled sun next to a swirl moon (#18).
  Global, so it is SigLIP's to see (all three of its heads read the whole image) and the pixel critic's crops
  cannot. No term: no hand-made loss knows what "holds the axe" means, and DINO's 0.927 is the check that it
  improves.
* **Signatures** (#38's corner scribble): the reals carry them, so it matches the data, not a tell. Making it
  controllable is a caption job (say "signed" in training prompts), for the quality phase below.
* **Posterisation** (#14, 5 colours, 1-bit blocks): one image, not the trend. The fakes have *more* colours than
  the reals (p50 52 against 34). No term.

Parity settles it: a critic at chance has no tell left that its architecture can read, so every such tell is learned
before parity, rare ones later than common ones, and the generator then learns to fool it. What has to be checked is
coverage, not patience: the pixel critic reads native texture in 64 px crops, SigLIP's three heads the whole image.
A failure mode gets its own term only if it is outside both (as orphans were in practice: the gradient did not point
at the fix), and that is what `pix_orphan_sense.py`'s kind of test answers.

**Later, once both critics sit at the floor: a quality anneal.** At par, the critics only tell us that DUO matches
the data's average, and the data's average includes its weak drawings. The next run swaps the critics' reals for
the corpus's best: the owner's 4s and 5s, and the taste model (`pref`) above a high cut. The critics then learn
only the quality gap, and the generator learns to close it. todo/181 holds it, gated on the floor.
