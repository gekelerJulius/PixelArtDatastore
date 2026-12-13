# Build order


1. **Data selection.** The four `gen_set_*` tables, with dedupe, source
   rebalancing and group-aware splits, and the loader's
   [augmentation](augmentation.md) policy. Everything else depends on this and
   nothing else can be validated without it. TODO 153; its parts are 50 (the
   `reject_p` cut), 86 (the taste cut), 93 (the transform) and 155 (the
   reference pairs, with 56's frames as the character half).
2. **`pad bench gen`.** Build the metrics before the models, so the first
   checkpoint is measurable on the day it exists. Grid integrity via `clean`
   first — it is the metric the whole design turns on. TODO 92.
3. **Scene LoRA, with a sprite arm.** Fastest route to something usable, and
   it validates the generate-then-`clean` loop end to end. It trains at 8x,
   from the VAE round trip (done/158, § 14jn). The sprite arm is the baseline step 5 must beat. TODO 156.
4. **Reference conditioning** on the scene model, crops first, then the pairs
   155 certifies. TODO 156.
5. **Sprite model**, resolution stages then the quality anneal, no phase 1
   (done/154). Built only if its kill-gate says it can beat step 3's sprite
   arm. TODO 157.
6. **Handoff**, once both exist. TODO 156.

**Proposal (2026-10-20):** [the first approach](first-approach.md) runs its
CPU toy, Iris round trip and memory gates now, beside step 1, and puts an
Iris-3B LoRA with a native-grid categorical head in step 3's slot, with
klein's run as the bench's reference arm. A draft until its gates read.
