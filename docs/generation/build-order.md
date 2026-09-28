# Build order


1. **Data selection.** The four `gen_set_*` tables, with dedupe, source
   rebalancing and group-aware splits, and the loader's
   [augmentation](augmentation.md) policy. Everything else depends on this and
   nothing else can be validated without it.
2. **`pad bench gen`.** Build the metrics before the models, so the first
   checkpoint is measurable on the day it exists. Grid integrity via `clean`
   first — it is the metric the whole design turns on.
3. **Scene LoRA.** Fastest route to something usable, and it validates the
   generate-at-512-then-`clean` loop end to end.
4. **Reference conditioning** on the scene model, crops first, pack pairs after.
5. **Sprite model**, resolution stages then the `notpix` anneal.
6. **Handoff**, once both exist.
