# 181. Quality anneal: DUO's critics shown only the best reals, once DUO is at par

* **Status quo** - DUO (todo/180) trains against critics that hold the whole gated scene set as "real", so at par
  it matches the data's average, weak drawings included. Hour 3: SigLIP C2ST 0.667, pixel 0.571, floor 0.475 / 0.430.
* **Improvement** - after DUO reaches the floor on both critics, resume it with the critics' reals restricted to
  the top of the corpus (owner 4-5s, `pref` above a high cut). Yardstick: owner A/B against the at-par checkpoint
  on matched prompts (`/ab`), plus the critics against the full set staying near the floor (no drift off the medium),
  prompt cos not below deploy.
* **Code ready** - partial: DUO's real sampler is one list (`real_nat`); needs a filtered id list and the A/B deck
  entry.
* **Time** - an hour of code; card hours as DUO's own; gated on todo/180 reaching the floor.

Why the critics and not a filtered fine-tune: the critics then learn only what separates great from average. A
plain fine-tune on the top slice loses the volume that taught the medium. See docs/generation/past-ddo.md § Hour 3's
failure modes.
