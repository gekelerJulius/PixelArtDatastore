## 154. The sprite model's phase 1 has no non-pixel data on disk (decided: dropped)

* **Status quo** - [sprite model](../../docs/generation/sprite-model.md#curriculum-a-quality-anneal-no-phase-1)
  opens its curriculum with 40% of steps on "everything, including smooth
  digital painting", so silhouette and anatomy come from non-pixel art before
  the anneal narrows to the grid. That data is the medium gate's retirements
  (`reason LIKE 'medium:%'`, ~1.80M rows), and `pad-purge` deletes their files
  daily as part of the REVIEW tier (`purge.REVIEW`, one row in `SAMPLE` = 500
  kept). A 1-in-200 census on 2026-10-19 found 2 of 9,003 such files on disk.
  The rows, their SigLIP2 vectors and their urls are kept. Meanwhile
  [data selection](../../docs/generation/data-selection.md)'s `sprite-pretrain`
  is "every live row past the gate", so the two documents disagree and
  neither has data for phase 1.
* **Improvement** - a decision, then whatever it costs. Three options:
  (a) drop phase 1 - pretrain on the 5.86M gated rows, which are already
  broad (scenes, 3.29M rows over 128px), and keep phases 2-3 as the anneal;
  (b) re-fetch a sample of `medium:` rows from their urls (the gate tier's
  urls served their own bytes 96-100%, per the note on `purge.GATE`; this
  tier is unmeasured), with the purge's grace and sample rules keeping them;
  (c) take `medium:%` out of `purge.REVIEW` from now on, so new arrivals
  build up a phase-1 pool. The yardstick for (a) against (b) is build step 5's
  own ablation: grid integrity and prompt cosine on the eval prompts,
  phase-1-on against phase-1-off at equal steps. It cannot be read before a
  sprite model exists, so the decision is whether to keep the option open.
* **Code ready** - (a) and (c) are one-line changes; (b) needs a fetch yield
  measured on 200 urls first (minutes, CPU and network).
* **Time** - the owner's call; (b)'s yield check is ~30 min.

**2026-10-19, decided (owner): (a), drop phase 1.** The purge goes on as it
is. The sprite curriculum is now pixel art from the first step - every gated
row that fits a stage plus grid-aligned scene crops, then the quality anneal
with a 10% replay of the first phase - and the semantic breadth phase 1 was
for comes from the text encoder, REG/REPA and, if `pad bench gen` shows
vocabulary gaps, klein sprites snapped through `clean`
([sprite model](../../docs/generation/sprite-model.md#curriculum-a-quality-anneal-no-phase-1)).
The same review added TODO 158 (klein's VAE round trip) and made klein's
sprite arm the bar 157 has to beat.
