# Why the split

part of [Plan, compose, paint: the review before it is built (2026-10-28)](../plan-compose-paint.md) · next: [Is
composition a prompt problem?](02-is-composition-a-prompt-problem.md)

`probes/handoff_level.py` abstracts the deploy draws (`s128_ddo_cfg4.5`) and their prompts' reals the same way,
then asks SigLIP to tell them apart. Each draw shares a fold with its own prompt's real, so an identical pair
reads 0.5.

| level | ident | pool2 | pool4 | pool8 | km8 | km4 |
|---|---|---|---|---|---|---|
| AUC | 0.915 | 0.903 | 0.853 | 0.790 | 0.891 | 0.866 |

**No hand-off level is safe.** Even at 8x8 Oklab blocks, where palette, dithering and detail are gone, the
draws are told apart 79% of the time. What remains at pool8 is composition: the draws are simple centred
subjects, and the reals are busy scenes. So a painter trained on abstract(real) -> real would see test inputs
unlike its training inputs at every level, and could not repair composition however good it was.

That splits the job:

* **Composition** is decided before the first pixel, by what the composer is asked for and how it samples.
  The planner works here.
* **Rendering** is the painter's job. It is trained on drafts the composer actually makes, not on abstracted
  reals (below).
