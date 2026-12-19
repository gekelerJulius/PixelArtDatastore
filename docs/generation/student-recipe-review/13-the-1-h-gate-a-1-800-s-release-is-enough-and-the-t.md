# The 1 h gate: a 1,800 s release is enough, and the trunk has stalled at 2e-4 (2026-10-25)

previous: [Guidance scale and noise-split sampling are not a lever
(2026-10-25)](12-guidance-scale-and-noise-split-sampling-are-not-a.md) · part of [The student's training recipe,
reviewed before the 48-hour corpus run (2026-10-24)](../student-recipe-review.md) · next: [WSD-S cycle 1 at 2e-4: no
gain on scenes, a gain on the owner's taste (2026-10-25)](14-wsd-s-cycle-1-at-2e-4-no-gain-on-scenes-a-gain-on.md)

`scratchpad/chain_gate.sh` cooled off 15 h and off 8 h with a 1,800 s 1-sqrt decay and the pref mix, then benched both
on `scene128`.

| release | pixel_ens | against |
|---|---|---|
| g15_r (1,800 s off 15 h) | 0.682, best yet | `cool_r` (5,400 s off 15 h) -0.014 [-0.057, +0.032]; `repa_54k` -0.116 [-0.171, -0.057] |
| g8_r (1,800 s off 8 h) | 0.691 | g15_r +0.009 [-0.032, +0.049]; `best_9h` -0.035 [-0.089, +0.020] |

The short sqrt decay costs 0.0025 of held-out loss (0.1433 against 0.1408) but nothing on the bench: its interval
excludes a loss worse than +0.032, a third of what the decay itself buys. It stays as the release, at a third of the
card. g8_r against g15_r has the interval [-0.032, +0.049], with loss 0.1432 against 0.1433. So the seven hours from
8 h to 15 h at 2e-4 bought nothing a cooldown can reveal. That is the stall the falling peak was gated on, and
`release.env` now carries `TRUNK_EXTRA="LR=1e-4"` from cycle 2. Cycle 1 read the file before the edit and runs at
2e-4, which makes it the same-peak WSD-S control for cycle 2's step-down.
