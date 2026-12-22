# 12. `neighbours` — what the artists of the *nearest* images called them

> **Retired as a stage 2026-10-16** with `attrs`, its one reader (todo/done/141). `neighbors.run` stays callable. What
> follows is the stage as it ran.


For 11,496 images (1.7%) align scores **every** source below `GATE`: florence2
invented a subject, the tagger reached for its nearest anime prior, the post
said nothing. `attrs` has nothing left to reconcile — every opinion is wrong.

SigLIP2 still places those images correctly. The tree-human hybrid florence2
called "a woman with long, flowing hair" has as its nearest neighbours images
their own artists titled *Tree Golem animations*, *PixelDailies Day 132: Ent*,
*The Dendron* and *Leshy*. Four artists, one subject, and free — the vectors
are already stored.

Three rules keep it from becoming a second florence2:

* **Quorum, not radius.** A keyword needs `QUORUM` (3) of the 16 neighbours
  behind it, and identical texts collapse to one vote first, or a split sheet
  hands the quorum to a single post. No radius works: the tree hybrid's nearest
  usable neighbour is at distance 0.77 and the toilet-paper sprite's at 0.37.
* **Keywords, not a caption.** Neighbours describe *different* pictures, so the
  output names a kind of thing and nothing about this image's own colours or
  layout. `attrs.DESCRIBERS` says so, and ranks it under the dataset's own
  caption and over every model.
* **Grounded before it counts.** On 28 flagged images about half the answers
  were right (`alien xenomorph` for a pixel Aliens poster, `mantis insect
  amber`, `world map` for Westeros) and half were not (`pixel art cherries` for
  boxing gloves, `kirby` for a pig, `steam wishlist`). The model answered NONE
  once in 24, so the quorum alone is not enough: `attrs` admits the keywords
  only once `align` has scored them against the image and they cleared `GATE`.
  Free, and it is the referee that flagged the row in the first place.

That last measurement was taken before `artist-focus` had distilled the pool —
`steam wishlist` is a devlog leaking out of a raw title — which is why the
stage sits behind it.

One matmul per batch through `dupes.vectors` + `dupes.topk_sim`, not an index
query per image (sqlite-vec's kNN was 1.1s an image warm, 8.8 days
corpus-wide, when this was written) — dropped (`pipeline._free_vram`) before the first LLM call,
or llama-server cannot get the card and every row comes back 500.
