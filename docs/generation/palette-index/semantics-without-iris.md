# Objects and semantics without Iris at draw time (2026-11-10)

Part of [the native palette-index model](../palette-index.md).

**Correction (2026-11-11 05:25): the conditioning was misaligned in training.** `g2_index.crops` drew each crop from a
random member of the batch's rows, so crop k was not row k. Every caption (G2, g3a, g3b) and every retrieved reference
(G4) was paired with another image's crop, and the models learned to ignore them. "The caption is ignored" and the zero
caption gaps are that bug, not a finding. The texture results (DINO 1.000, blobs or speckle) do not depend on it. Fixed
in `crops`; g3a is retrained, G4 is open again.

**Question (owner, 2026-11-10).** The small model has to learn objects from somewhere. Must it be the 3B Iris as a
composer, which costs its speed, or can it learn them another way?

**Sources, with what is known of each:**

| source | for | against | status |
|---|---|---|---|
| **Retrieval**: the prompt retrieves a real, and its token map is an input | objects and layout from the corpus, for free | a lookup passes the bench (M3: 95% near-copies); Iris editing a retrieved real read 0.777 SigLIP | **G4** |
| **Iris as an offline teacher by data**: its finished best-of-n draws become training pairs | Iris's objects, with no Iris at draw time | Iris's texture is DINO's tell, so take only the coarse layout (a 1/4 index map) and texture from reals | waiting on G2/G4 |
| **REPA** to SigLIP2 / DINO features | already in the student plan; cheap | from scratch it did not carry content alone (R@1 0.48) | add-on |
| **The corpus with captions** | the honest route | slow | the default |
| Distribution matching against Iris (DMD) | the strongest transfer | runs the 3B model every step, which loses the speed | not for this model |
| MSE onto Iris's x0 (OPKD) | | blurs: pixel 0.625 -> 0.978 | ruled out |

**G4** (`scratchpad/g2_index.py`, `REF=1`, out `scratchpad/g4/`). G2's model with the retrieved real's token map
appended to the transformer's sequence. Retrieval is SigLIP2 text -> emb_image, top 1 among the training rows, the
same in training and at draw; in training a row's own copies and recolours (image cos >= 0.95) are excluded.

Arms: the G4 draws, and `ref` (the retrieved real itself, M3's lookup). Result (2026-11-11): **failed** like G2. 60 min,
held-out CE 1.03 at 30 min; DINO 1.000 on every arm (camouflage at 8 rounds: edge 0.173; blobs at 32: edge 0.036, run_px
20.5), while `ref` itself reads 0.519. Another image's map appended as tokens gives the model no layout of its own.
Pass: R@1 above G2's with
texture held, **and novelty near the reals' level**. `probes/novelty.py` must run on the draws. Also report cos to
their own reference, or the model is copying it.

**Distilling Iris while keeping the small model:**
* learn from Iris's samples, not its means;
* pick those samples by verdict first (best-of-n by the head, which transfers: todo/189);
* keep only what Iris is good at (layout, objects) and leave the texture to reals.
