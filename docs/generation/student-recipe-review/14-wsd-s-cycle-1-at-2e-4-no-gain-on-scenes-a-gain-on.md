# WSD-S cycle 1 at 2e-4: no gain on scenes, a gain on the owner's taste (2026-10-25)

previous: [The 1 h gate: a 1,800 s release is enough, and the trunk has stalled at 2e-4
(2026-10-25)](13-the-1-h-gate-a-1-800-s-release-is-enough-and-the-t.md) · part of [The student's training recipe,
reviewed before the 48-hour corpus run (2026-10-24)](../student-recipe-review.md) · next: [The deploy palette finish is
now worth 0.15 of pixel_ens, and SigLIP is the whole gap
(2026-10-25)](15-the-deploy-palette-finish-is-now-worth-0-15-of-pix.md)

Cycle 1 resumed from g15_r, ran 3 h at the 2e-4 peak, and released through the same 1,800 s sqrt pref-mix cooldown
(w1_r, held-out loss 0.1423).

| release | bench | pixel_ens | against |
|---|---|---|---|
| w1_r | `scene128` | 0.711 | g15_r +0.029 [-0.007, +0.063]; `cool_r` +0.015 [-0.029, +0.060] |
| p_w1_r | `pref128` | 0.657 | `p_cool_r` -0.050 [-0.094, -0.006] |

On scenes the cycle bought nothing: the interval allows a gain of at most 0.007 and leans towards a loss. On the
owner's 4-5 held-out set it beats `cool_r` by 0.050, which excludes zero. Two cooldowns through the pref mix (g15_r
then w1_r) seem to move the model towards what the pref set rewards, and away from the scenes. This is my reading, and
nothing tested it. SigLIP is 0.998-1.000 on both. So the same-peak control repeats the gate's finding that 2e-4 has
stalled, and cycle 2 at 1e-4 is the test of the step-down.

Cycle 2's trunk died at its first new bucket shape in Inductor's mix-order reduction (`CantSplit` on a symbolic
range), before it saved anything. `COMPILE=blocks` now turns that pass off, and the chain restarted at cycle 2 from
the w1_r weights (`I0=2 S=68400 prev=w1_r`).
