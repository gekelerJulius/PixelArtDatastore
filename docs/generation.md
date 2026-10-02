# Generation

How the corpus described in [dataset.md](dataset.md) becomes two generative
models. This document is the design and the reasoning behind it; it is written
so that implementation can start without redoing the survey.

**One section is one file under [generation/](generation/); this file is the reading order.**

Nothing here is built yet. Everything it depends on — `clean`, `groups`,
`image_stats.notpix`, `emb_image`, `attrs`, `variants`, `dupe_edges` — already is.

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
