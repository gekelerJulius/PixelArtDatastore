# Implementation checks

previous: [Alternatives](04-alternatives.md) · part of [Plan, compose, paint: the review before it is built
(2026-10-28)](../plan-compose-paint.md) · next: [What each result means](06-what-each-result-means.md)

Found and fixed while preparing this:

* **Wrong bench.** `palgate`'s scene arms were scored against drawn128's reals, because BENCH was left at its
  default. `bench.score` now refuses an arm whose draws are not at the bench's sizes. Re-scored on scene128, all
  three palette arms are worse than deploy on pixel: r128 +0.046 [+0.001, +0.094], r256 +0.060 [+0.021, +0.098],
  dhold +0.026 [+0.000, +0.054] (dhold also +0.009 SigLIP).
* **Stale vector cache.** `bench.fake_vecs` cached vectors by arm name. The pool picks went to the same
  directory as the corpus picks, so they would have been scored with the old images' vectors. The cache is now
  keyed by the pixels as well (`tests/test_probe_bench.py`).
* **Florence2 writes blank lines.** Prompts are split on "\n\n" (style paragraph last, for STYLE_CFG), so an
  unnormalised description would have moved part of itself into the style row. `plan_prompts.desc` joins on
  whitespace.
* **Text-encoder OOM.** plan_prompts loaded the text tower onto a card a draw was using; it runs with
  PAD_DEVICE=cpu.
* **Leakage.** Retrieval excludes the target, its dupe_edges neighbours and image cos >= 0.9. Copies, recolours
  and frames sit at p50 0.990 (duplicates.md § 13).
* **Token budget.** Longest plan prompt 265 tokens, under 295; none truncated, so no style paragraph is lost.

Known limits, not bugs:

* 15 of the 128 bench reals have dupe_edges neighbours in the training pool. That is a small leak in the
  composer's favour, and it is the same for every arm.
* n = 128 pairs. A ladder AUC has a 95% interval of about ±0.05, so an arm must move pool8 by more than that to
  count. The paired diffs from `scores.npz` are tighter.
