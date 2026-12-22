# WSD-S cycle 2 at 1e-4: a tie again, so the trunk has stalled on the bench (2026-10-26)

previous: [The deploy palette finish is now worth 0.15 of pixel_ens, and SigLIP is the whole gap
(2026-10-25)](15-the-deploy-palette-finish-is-now-worth-0-15-of-pix.md) · part of [The student's training recipe,
reviewed before the 48-hour corpus run (2026-10-24)](../student-recipe-review.md) · next: [Autoguidance on g15_r: no arm
helps SigLIP, which is what it was for (2026-10-26)](17-autoguidance-on-g15-r-no-arm-helps-siglip-which-is.md)

Cycle 2 used a 1e-4 peak, half of cycle 1's. Held-out loss fell all through it: 0.1423 at w1 and 0.1371 at the
end of the trunk, then 0.1365 at the release. The bench did not follow:

| release | scene128 pixel_ens | SigLIP | pref128 pixel_ens |
|---|---|---|---|
| g15_r (gate) | 0.682 [0.613, 0.748] | 0.997 | - |
| w1_r (2e-4) | 0.711 [0.643, 0.776] | 0.998 | 0.657 |
| w2_r (1e-4) | 0.706 [0.639, 0.767] | 0.996 | 0.700 |

Paired, w2_r is -0.005 [-0.039, +0.030] against w1_r and +0.010 [-0.028, +0.048] against `cool_r`. Pref128 is
-0.006 [-0.054, +0.039] against `p_cool_r`. SigLIP moved -0.003 [-0.006, -0.001]: real, but measured from 0.999
down to 0.996. Three releases, 15 h of trunk between them, each tie at +-0.04. The flow loss still buys a lower
number and no longer buys a better sample on either critic. That is the stall cue this recipe named for the next
lever. Cycle 3 keeps the card busy while autoguidance is tested and the adversarial stage is written.
