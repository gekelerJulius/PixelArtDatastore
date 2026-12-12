# Queued steps, each with its outcomes and the next step for each

previous: [The soft share is the palette's (TODO 171)](11-the-soft-share-is-the-palette-s-todo-171.md) · part of [Past
DDO: what the critics read, what the literature adds, and the next steps per outcome](../past-ddo.md) · next: [The pixel
critic's gate: orthogonal to SigLIP at any receptive field
(2026-10-30)](13-the-pixel-critic-s-gate-orthogonal-to-siglip-at-an.md)

1. **DDO round 2** (done: W = round 1, see above; tau 5e-3 saturated too, so DDO self-play is closed). Every arm is
   scored raw
   *and* at chroma x0.8, since raw saturation now dominates the pixel critic.
   - *Both critics at or below round 1 at x0.8, with large-canvas edge held.* W = round 2 goes
     to chain-v.
   - *Round 2 is worse at x0.8, or loses edge.* W = round 1 goes to chain-v, and round 3, if
     run, takes CFG 3 fakes.
   - *Raw chroma climbed again.* DDO is learning guidance overshoot. Round 3 runs only together
     with `RESCALE`.
2. **chain-v**: bench256 of W at `NCOL=prompt`, CFG 3, about 1 h 40 m; then `RESCALE=0.7` on
   the 64 bench, about 25 min.
   - *Both critics' n = 256 CIs at x0.8 sit inside the floor ± 0.05 (a TOST against the floor
     with that margin), memorisation gap CI covers 0, and R@1 holds.* This is the claimed pass.
     Run 161's full bar (dither on request, PRDC) and 165's exam, write it up, and set the
     sampler default to `CHROMA` or `RESCALE`, whichever ties.
   - *x0.8 passes on the held-out 64 but not on the drawn 192.* The factor was fitted to the
     bench. Re-pick it on the drawn half only and certify on the held-out half, or switch to
     `RESCALE`, which has no per-bench factor.
   - *`RESCALE=0.7` reaches x0.8's chroma and critics.* It becomes the default, being the cause
     fixed rather than the symptom. If it desaturates but loses detail, keep `CHROMA` and try
     APG ([Sadat et al. 2024](https://arxiv.org/abs/2410.02416)).
   - *The pixel critic still separates with chroma matched.* Re-run `critic_why.py` on the new
     fakes. The next statistics in line are luminance high frequency and soft share.
3. **DDO hygiene** (done: no memorisation, bf16 noise 0.05 against the 0.3 bar; the fake term saturated, see above): d
   on held-out fakes, then bf16
   against fp32 Delta.
   - *Held-out fakes near 0.* The rounds learn the sample set, so draw 1024-2048 fakes.
   - *bf16 noise of 0.3 tau or more.* Run the reference and the loss in fp32.
   - *Neither.* Keep the setup, and lower the LR from round 3.
4. **Named-stats critic as a standing bar row** (CPU, done in `critic_why.py`). A pass on both
   named critics with this one above 0.6 is reported as such and not rounded up. Its two open
   statistics are what further DDO rounds are judged on.
5. **Dither on request** (`dith` arm when the prompt carries the tag; about 25 min of card).
   - *Dither rho rises and the pixel critic holds.* It joins the default.
   - *The critic rises.* Ordered dither reads mechanical, so restrict it to wide flat ramps, or
     drop it and let DDO rounds carry dither.
6. **If DDO stalls on high-frequency luminance:** discriminator guidance (Kim 2023) with a
   time-conditioned pixel CNN trained on the fakes, then ADT-style adversarial tuning with the
   flow loss kept. TODO 163 (the refiner) stays the fallback for texture.
