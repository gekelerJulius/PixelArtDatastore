# The order

previous: [Pixel-space caveats from the 2025-26 papers](04-pixel-space-caveats-from-the-2025-26-papers.md) · part of
[Detail without a fight: where the Iris LoRA loses it, and losses that agree with MSE](../detail-without-a-fight.md) ·
next: [Where it is lost, measured (2026-10-22)](06-where-it-is-lost-measured-2026-10-22.md)

1. **chain-r (running):** snap vs pal, CFG 3 vs 1, AG weight 2.
2. **Sampler sweep, about 1 h, no training:** guidance interval (0.22,
   0.84) and (0, 0.7) at CFG 3, later projection (T_FIT 0.2), and SDEdit
   from real at t0 = 0.3 / 0.5 / 0.7. Pick the best sampler by edge density
   and both C2STs.
3. **DDO kill-gate:**
   - 512 guidance-free samples from EMA30 (about 50 min);
   - one hour of DDO at α = 4, β = 0.05 (the paper's EDM pair), with the
     reference frozen;
   - benched with step 2's sampler.
   - Yardstick: pixel and SigLIP C2ST below EMA30's 0.610 / 0.572, with edge
     density up. Then α/β and self-play rounds.
4. **TODO 162's SIZE arm** (one hour, ready). Its DENSE arm is dropped: it
   trains on a tilted distribution, so its samples cannot match the full
   bench by construction.
5. **Discriminator guidance** on DDO's samples, if DDO stalls. Then 163,
   then 166.
