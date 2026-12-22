# § 14kl. SigLIP tells every scene arm from the reals by lost fine detail, and SANA's VAE alone starts it (2026-10-27)

Probe: `probes/siglip_why.py` (`cpu`, `sana`, `score`), `BENCH=scratchpad/scene128`, SANA LoRA s8615. Output:
`scratchpad/siglip_why_full.txt`. Tests: `tests/test_probe_siglip_why.py`.

**Why it was asked.** Every scene arm since 2026-10-20 scores SigLIP 0.84-0.99, and so does gate 2's recon ceiling
(0.929). The recon ceiling is scene128's own reals, passed through SANA's x0 at t 0.3 and then the renderer, so its
composition and palette are the reals'. § 14ke cleared the embedding path, but only through a score that leaks
twins (0.092). So it was still open whether the critic reads a confound or something we generate.

**Method.** Every arm is a known transform of the same 128 reals. Each is scored by the bench's probe (logistic,
C=1, on SigLIP2 vectors) with a real and its transform kept in one fold (GroupKFold 5), so an identity transform
reads 0.5. The columns:

- `auc`: against the stored reals.
- `vs_ident`: against the reals re-embedded through the fakes' path, which takes the path out of the score.
- `xfer`: a probe trained on arm-vs-real, scored on the reference generated arm (`ft86150.6_pal`) in held-out
  groups. It asks whether the generator carries this arm's tell.
- `_snap`: every pixel mapped to the nearest colour the real itself uses, so the palette is exact.

At n=128 a class, an AUC's standard error is about 0.035 near 0.6 and 0.025 near 0.9.

| arm | pixels changed | auc | vs_ident | xfer |
|---|---|---|---|---|
| ident | 0.000 | 0.622 | 0.500 | 0.464 |
| quant (k-means at the budget) | 0.115 | 0.621 | 0.510 | 0.476 |
| speckle 5% (palette-legal) | 0.012 | 0.621 | 0.601 | 0.575 |
| chroma x0.8 | 0.895 | 0.657 | 0.627 | 0.438 |
| palette finish (student_pal) | 0.902 | 0.662 | 0.688 | 0.621 |
| down2, snapped | 0.286 | 0.700 | 0.876 | 0.861 |
| blur 0.6, snapped | 0.241 | 0.776 | 0.808 | 0.730 |
| blur 1.0, snapped | 0.332 | 0.925 | 0.946 | 0.915 |
| SANA VAE, snapped | 0.341 | 0.801 | 0.827 | 0.880 |
| SANA VAE | 0.897 | 0.928 | 0.950 | 0.887 |
| x0 t 0.1, snapped | 0.369 | 0.837 | 0.870 | 0.906 |
| x0 t 0.3, snapped | 0.453 | 0.913 | 0.937 | 0.937 |
| x0 t 0.3 | 0.967 | 0.986 | 0.988 | 0.921 |
| x0 t 0.6, snapped | 0.594 | 0.989 | 0.992 | 0.941 |
| recon (x0 t 0.3 -> renderer, real palette) | 0.575 | 0.939 | 0.951 | 0.948 |
| gate 2 baseline ft86150.6_pal | 0.995 | 0.986 | 0.989 | (ref) |

**One confound is real but small.** Stored and re-embedded vectors of the identical images separate at 0.622,
so the bench's SigLIP floor is about 0.62, not 0.5. That is 0.12 of a gap that reaches 0.49.

**Palette and colour are ruled out.** Quantising to the budget, palette-legal speckle and chroma each read
0.51-0.63 vs_ident. The whole finish reads 0.688, at most 0.19 above chance against the generated arms' 0.49.
None of them transfers to the generator (xfer <= 0.62).

**The tell is softened fine detail.** A one-pixel blur, snapped back onto the real's exact palette, changes a
third of the pixels and reads 0.946. That equals the recon ceiling (0.951), and its probe catches the generator
at 0.915. A 2x downsample (0.876 / 0.861) does the same thing more weakly.

**SANA's VAE starts it, and the renderer gives none of it back.** An encode-decode round trip with no generation,
snapped to the exact palette, already reads 0.827, and its probe catches the generator at 0.880. Each step of t
softens further: 0.870 at t 0.1, 0.937 at 0.3, 0.992 at 0.6. The renderer's output at t 0.3 (0.951) scores the
same as merely snapping its condition (0.937). On what SigLIP reads, it restates the soft condition with hard
edges and invents none of the detail the condition lacks. CE alone gives it no reason to: the condition carries
no hint of where that detail goes.

**What this changes.** No sampler, palette or finish can pass this critic. Detail has to be produced, either by
a stage trained against the critic (pix_adv, D on C) or by conditioning on less than SANA's VAE removes. One
renderer bug turned up on the way and is fixed: k-means gives duplicate palette slots on crops with fewer colours
than k (31% of scene crops at k 16, 76% at k 64), and per-slot CE paid ln 2 on every such pixel. `masked_loss` now
scores the colour, so held-out CE before 2026-10-27 is not comparable with CE after it.
