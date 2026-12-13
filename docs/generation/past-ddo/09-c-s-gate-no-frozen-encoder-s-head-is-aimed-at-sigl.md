# (c)'s gate: no frozen encoder's head is aimed at SigLIP's gap (2026-10-22)

previous: [(d)'s gate: Iris's own tokens read less than DINO does
(2026-10-22)](08-d-s-gate-iris-s-own-tokens-read-less-than-dino-doe.md) · part of [Past DDO: what the critics read, what
the literature adds, and the next steps per outcome](../past-ddo.md) · next: [chain-af: 25 steps, the padding kept, and
two recall arms (2026-10-23)](10-chain-af-25-steps-the-padding-kept-and-two-recall.md)

DRL's reward is a linear head on frozen features, fitted reals-against-fakes. Resampling is its
training-free test: if picking the best of N seeds by that head does not move the bench's SigLIP
C2ST, training toward it will not either. `probes/reward_pick.py` takes W's 4 seeds of drawn128
(deploy sampler, 512 samples), fits each head on realctl's reals, never the bench's, and picks per
prompt with a fold that never saw that prompt. SigLIP's own head brackets what selection can buy:

| pick | SigLIP C2ST |
|---|---|
| one seed (no selection) | 0.805-0.830, mean 0.820 |
| CLIP B/32 | 0.814 |
| DINOv2-S / -B / -L | 0.805 / 0.794 / 0.806 |
| DINOv3-B / -L | 0.800 / 0.804 |
| SigLIP's own head (bound) | 0.754 |

The best frozen head (DINOv2-B) buys 0.026 of the 0.066 that selection can, and bigger encoders
are not closer. Their picks share little with SigLIP's: on the same samples DINO separates the
fakes at 0.964, but what it ranks as fakest within them is not what SigLIP ranks fakest. **DRL
(TODO 170(c)) is not booked.** Two things survive. DINOv2-S best-of-4 lowers the pixel critic
(0.599 -> 0.558) and named stats (0.781 -> 0.770), a cheap deploy option at 4x sampling. And the
bound itself, 0.754 against 0.820, says that most of the gap is not seed noise but sits in every
seed: it has to come from the model.
