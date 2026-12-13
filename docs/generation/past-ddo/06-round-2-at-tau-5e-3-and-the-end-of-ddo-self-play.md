# Round 2 at tau 5e-3, and the end of DDO self-play

previous: [Round 2, and why it bought nothing](05-round-2-and-why-it-bought-nothing.md) · part of [Past DDO: what the
critics read, what the literature adds, and the next steps per outcome](../past-ddo.md) · next: [ADT, 2 h from W:
nothing moved (2026-10-22)](07-adt-2-h-from-w-nothing-moved-2026-10-22.md)

chain-z re-ran round 2 with DDO_TAU 5e-3 and nothing else changed. Over windows of six logged
steps up to step 474, d_fake averaged -4.9, -13.3 and -6.7, against d_real at -0.3 to -0.5. That
is round 2 at 1e-3 again: the model pushed its error on its own samples five times further, so
d = (err_ref - err)/tau landed in the same place. **The prediction above is refuted.** The fake
term saturates at any tau, because the fakes are separable from the reals. It does not matter how
the separation is scaled. The run was stopped at 25 minutes. Round 1's own gain was read on the
64 bench that bench256 later failed, so DDO has no measured gain left that survives n = 256.

**The drawn128 baseline** (bench256 positions 64-191, `probes/bench256.py` DEV=1; W, deployed
sampler) is what every arm from here is screened against. Pixel C2ST 0.603 [0.534, 0.675], SigLIP
0.827 [0.773, 0.875], named-stats 0.799 [0.742, 0.851]. Recall 0.725 against a floor of 0.833
[0.812, 0.861], precision 0.828, R@1 0.922 (reals 0.891). Fake against real medians: dither 0.0015
vs 0.0052, edge 0.223 vs 0.194, isolated 0.054 vs 0.038, hf 0.114 vs 0.151. On the full 256,
holding the drawing's checkers on dither-tagged prompts reads 0.623 / SigLIP 0.851, the same as
without it.

**ADT's kill-gate passes** (`probes/dino_c2st.py`). A linear probe on frozen DINOv2-S, using the
features ADT's critic heads read (hidden states 3/6/9/12, mean-pooled), separates bench256's W
fakes from their reals at AUC **0.964 [0.950, 0.976]**. SigLIP in the same script reads 0.859. The
per-sample ranks agree: rho(DINO, SigLIP) is +0.67 overall, +0.29 within fakes and +0.40 within
reals. So a DINO critic has plenty to learn, and what it flags is mostly what SigLIP flags.
Within fakes the agreement is only 0.29, which is the risk: ADT can win against DINO on cues
SigLIP does not weigh. chain-aa runs ADT (`ADT=1` in `probes/iris_caption.py`, 2 h from W) and
then CADS (0.7, 0.95, 0.25) on W, both on drawn128.
