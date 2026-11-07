# Generation

How the corpus described in [dataset.md](dataset.md) becomes two generative
models. This document is the design and the reasoning behind it; it is written
so that implementation can start without redoing the survey.

**One section is one file under [generation/](generation/); this file is the reading order.**

Nothing here is built yet. Everything it depends on — `clean`, `groups`,
`variants`, `dupe_edges`, `emb_image`, the gate (`pix_conf`, `reject_p`),
`image_author` and `nouns.captions` — already is (2026-10-19; `attrs`, which an
earlier draft leaned on, is retired). Each build step is a TODO entry:
[build order](generation/build-order.md) names them.

* [Where the generator stands: what was tried, what is missing, why, and the way on](generation/where-we-stand.md) (2026-10-23)
* [The current recipe: data, model, loss, sampler, and what is still wrong](generation/current-recipe.md) (2026-10-23)
* [The first approach: one recipe from the three drafts](generation/first-approach.md) (draft, 2026-10-20)
* [The target: pixel art like the 4s and 5s](generation/the-target.md) (draft, 2026-10-19)
* [Learning pixel art at the root: output space, loss, data](generation/learning-pixel-art.md) (draft, 2026-10-20)
* [Dithering: the in-between colour, drawn with two](generation/dithering.md) (draft, 2026-10-20)
* [Detail without a fight: where the Iris LoRA loses it, and losses that agree with MSE](generation/detail-without-a-fight.md) (draft, 2026-10-21)
* [Past DDO: what the critics read, what the literature adds, and the next steps per outcome](generation/past-ddo.md) (2026-10-22)
* [Why guidance works here: outlier removal on a non-convex medium, what the literature says, and the levers left](generation/why-guidance-works.md) (2026-10-24)
* [The last results, re-read: what held, what was missed, and the route the literature adds](generation/rereading-the-last-results.md) (2026-11-07)
* [Prompt-specific draws without CFG: what else pushes off the typical image](generation/beyond-guidance.md) (2026-11-07)
* [Requirements](generation/requirements.md)
* [The split](generation/the-split.md)
* [Why the split falls where it does](generation/why-split-falls-where.md)
* [Sprite model](generation/sprite-model.md)
* [Scene model](generation/scene-model.md)
* [Conditioning text](generation/conditioning-text.md)
* [Data selection](generation/data-selection.md)
* [Augmentation](generation/augmentation.md)
* [Handoff between the two models](generation/handoff-between-two-models.md)
* [Alpha](generation/alpha.md)
* [Evaluation](generation/evaluation.md)
* [Scope, and the cloud question](generation/scope-cloud-question.md)
* [Build order](generation/build-order.md)
* [Open questions](generation/open-questions.md)
* [The student's architecture](generation/student-architecture.md) (2026-10-23)
* [The student's training recipe, reviewed](generation/student-recipe-review.md) (2026-10-24)
* [The student's data, reviewed: backgrounds, augmentation, a pref anneal](generation/student-data-review.md) (2026-10-25)
* [Student DUO: Iris's adversarial recipe on the 97M student](generation/student-duo.md) (2026-11-01)
* [What a 10-minute budget per image changes, and what it does not](generation/time-budget.md) (2026-10-26)
* [Is iterating enough? The structural limits, the moonshots, and their gates](generation/paradigm.md) (2026-10-27)
* [Plan, compose, paint: the review before it is built](generation/plan-compose-paint.md) (2026-10-28)
* [Stop tuning, change the regime: the moonshot portfolio and its gates](generation/moonshots.md) (2026-10-29)
* [Many references, and a vocabulary of artists' patches: the owner's two ideas, gated](generation/multiref-and-tokens.md) (2026-10-29)
