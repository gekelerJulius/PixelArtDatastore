# The pixel critic's gate: orthogonal to SigLIP at any receptive field (2026-10-30)

previous: [Queued steps, each with its outcomes and the next step for
each](12-queued-steps-each-with-its-outcomes-and-the-next-s.md) · part of [Past DDO: what the critics read, what the
literature adds, and the next steps per outcome](../past-ddo.md) · next: [DUO's first two hours, and Iris's base in int8
(2026-10-30)](14-duo-s-first-two-hours-and-iris-s-base-in-int8-2026.md)

The owner's next design is a live discriminator on native pixels. `probes/pixel_pick.py` runs (c)'s resample test
with a CNN trained on native crops (realctl's reals against the other folds' fakes) in place of a frozen head, on
the same 512 samples:

| pick | SigLIP C2ST | rho to SigLIP's head within fakes |
|---|---|---|
| one seed (no selection) | 0.805-0.830, mean 0.820 | |
| c2st.net, 32 px crops (~18 px receptive field) | 0.821 | +0.003 |
| 5-stage CNN, 64 px crops (whole sprite) | 0.800 | -0.009 |
| DINOv2-B head | 0.794 | |
| SigLIP's own head (bound) | 0.754 | |

What a pixel critic finds fake is unrelated to what SigLIP finds fake, local or global. So a pixel critic alone
buys pixel statistics and leaves SigLIP's gap, and the semantic half has to come from a critic in a semantic space.
The run built on this trains both live and separately: a head on SigLIP features for the gap, a native-pixel critic
for the speckle that head's gradient asks for (pix_adv's failure), each retrained every step on a replay of recent
fakes, with DINO and the speckle statistics held out as the gaming check.
