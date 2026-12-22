# chain-af: 25 steps, the padding kept, and two recall arms (2026-10-23)

previous: [(c)'s gate: no frozen encoder's head is aimed at SigLIP's gap
(2026-10-22)](09-c-s-gate-no-frozen-encoder-s-head-is-aimed-at-sigl.md) · part of [Past DDO: what the critics read, what
the literature adds, and the next steps per outcome](../past-ddo.md) · next: [The soft share is the palette's (TODO
171)](11-the-soft-share-is-the-palette-s-todo-171.md)

W on drawn128 at 25 steps, one seed, Potts and chroma x0.8 (`scratchpad/chain_fast2.sh`):

| arm | SigLIP | pixel | named | recall | R@1 |
|---|---|---|---|---|---|
| 50 steps (d128_r1_style6) | 0.827 | 0.603 | 0.799 | 0.725 | 0.922 |
| 25 steps | 0.813 | 0.579 | 0.777 | 0.701 | 0.938 |
| 25, padding trimmed | 0.812 | 0.693 | 0.833 | 0.724 | 0.922 |
| 25 trimmed, CFG only below t 0.7 | 0.856 | 0.655 | 0.781 | 0.545 | 0.766 |
| 25 trimmed, CFG 2 / STYLE_CFG 4 | 0.793 | 0.578 | 0.779 | 0.663 | 0.906 |

25 steps is 50's equal and is the deploy default now. The LoRA trained on real tokens only, yet
the padded caption the base trained on draws better pixels (0.579 against 0.693 on the same seeds),
so TRIM stays off. The guidance interval loses on everything, as it did before. Lower guidance did
not buy recall (0.663): the narrowness is not CFG's alone. The CADS arm came out with R@1 0.008
and SigLIP 1.000, which is the condition destroyed, not a measurement; it is not read.
