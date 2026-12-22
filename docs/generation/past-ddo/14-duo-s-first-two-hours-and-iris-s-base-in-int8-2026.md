# DUO's first two hours, and Iris's base in int8 (2026-10-30)

previous: [The pixel critic's gate: orthogonal to SigLIP at any receptive field
(2026-10-30)](13-the-pixel-critic-s-gate-orthogonal-to-siglip-at-an.md) · part of [Past DDO: what the critics read, what
the literature adds, and the next steps per outcome](../past-ddo.md) · next: [Contradictory captions in PLAN
(2026-10-30)](15-contradictory-captions-in-plan-2026-10-30.md)

DUO (`probes/iris_caption.py`, `DUO=1`) trains the scene LoRA from DDO r1's `last.pt` against both critics live: a
head on SigLIP2 patch tokens and ImageNet ResNet-18 fed native crops at 4x NEAREST, its BatchNorm frozen at ImageNet
statistics because every critic batch is one class. Each critic's update count and pull follow its accuracy in a
0.6-0.8 band. Benched hourly on scene128 (`bench.py`, deploy draw, retrieved prompts), against DDO r1 (deploy):

| arm | pixel C2ST | SigLIP C2ST | KID | prompt cos vs deploy | DINOv2-S C2ST |
|---|---|---|---|---|---|
| DUO 1 h | 0.590, +0.004 [-0.054, +0.058] | 0.726, **-0.042 [-0.067, -0.018]** | 0.016 | +0.002 [-0.001, +0.004] | 0.955 |
| DUO 2 h | 0.636, +0.035 [-0.029, +0.096] | 0.713, **-0.055 [-0.096, -0.015]** | 0.014 | **+0.005 [+0.002, +0.008]** | 0.961 |
| DUO 3 h (int8 base) | 0.571, +0.015 [-0.043, +0.076] | 0.667, **-0.100 [-0.140, -0.062]** | 0.012 | +0.004 [-0.000, +0.007] | 0.927 [0.894, 0.958] |
| DUO 4 h (orphan term from 3.5 h) | 0.660, **+0.059 [+0.005, +0.113]** | 0.675, **-0.092 [-0.138, -0.046]** | 0.013 | +0.002 [-0.002, +0.007] | 0.925 [0.893, 0.953] |

SigLIP and the prompt improve; the pixel critic does not move inside +-0.06, and the fakes' orphan share holds at
0.12-0.15 against the reals' 0.06. Part of hour 2 was not trained: **139 of 1,127 steps OOMed and were skipped,
nearly all on the generator's adversarial (even) steps**, from 1 in 30 early in the hour to 1 in 4 after step
1,400, at every size down to 128x128. Late in the hour half the adversarial updates were lost, so hour 2's pixel
reading is not yet a reading of the method.

The bf16 frozen base is 6.0 of the card's 12 GB. `probes/iris_quant.py` asks whether it can sit there as torchao's
per-channel int8 under the LoRA, on 2 scene128 reals x 3 flow levels against bf16 with the same adapter: int8's
velocity error is **0.070 (max 0.131) of what the LoRA itself changes** in the velocity, and its LoRA gradient is
**cos 0.991 (min 0.981)** to bf16's. The base is 2.86 GB on the card. A 10-minute DUO run on it from the same
checkpoint skipped **0 of 106 steps** at 7.5-8.4 GB (bf16: ~11 GB), 336x256 scenes with the pixel critic training
included, at 0.8x bf16's step rate in the same minutes after a restart (6.0 against 4.8 s/step, 4.1 by its end).
In adversarial updates an hour that is a tie or better, with no bias against big scenes, so DUO trains on int8
from hour 3 and the hourly draws stay bf16, as deploy draws. Two traps on the way: without full activation
checkpointing autograd keeps every int8 Linear's dequantised bf16 weight for the backward (6 GB again), and Iris
checkpoints only in training mode.
