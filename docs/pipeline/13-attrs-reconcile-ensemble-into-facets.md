# 13. `attrs` — reconcile the ensemble into facets

> **Retired as a stage 2026-10-16** (todo/done/141, docs/measured/captioners.md § 14iy). Its facet fields were already
> paused, so it wrote only the `merged` caption, and nothing read that on a row with a vector: `nouns.captions` reaches
> it only on a row with none, the noun text beats it on the subject by +0.087 [+0.050, +0.122], and on the owner's
> whole-caption cards qwen3-vl alone beat the merge, 20 of 28 decided, 0.71 [0.51, 0.87]. 1.89M pending rows, 10-21 days
> of card, left the queue. Every stored `merged` row stays; `pad attrs --limit n` writes a teacher sample. What follows
> is the stage as it ran.


One text model reads every caption for an image plus the deterministic features
(size, colour count, palette, supplied as ground truth it may not contradict)
and writes one reconciled description, the `merged` caption. Rather than
forcing the captioners to agree on a schema, each writes free text and this
stage resolves them.

The ten facet fields - `style`, `medium`, `perspective`, `time_of_day`,
`setting`, `mood`, `objects`, `characters`, `items`, `scenery` - are **paused**,
written only under `--facets` (`attrs.FIELDS_FULL`): compared to a human for the
first time, three were constants (§ 12d), and the SEEN attributes now come from
`/label` and cheap instruments instead ([architecture.md](../architecture.md) § 3).
When the schema does run, two rules hold it together:

* **Every enum has an escape hatch** (`unclear`, `not applicable`, `no setting
  - isolated subject`) and every list may be empty. Constrained decoding
  returns one of the allowed values whatever the model thinks, so without a way
  to say "none" it must pick a real one — and a sword sprite on a black
  background would acquire a time of day. That is the same invention this
  stage exists to remove.
* **`medium` is allowed to say the image is not pixel art**, and must. A
  7016x4961 hand-drawn concept sheet was being written up as "pixel art sprite
  sheet"; generation.md's `notpix` curriculum *wants* digital painting in
  phase 1, honestly tagged. A wrong style is not a bad caption, it is a
  poisoned training condition.

Deliberately absent: hero and enemy. Nothing in an image says whether a goblin
is an ally, so that stays a prompt-time slot the game state fills, mapped onto
`characters`.

Sources are ranked, and the ranking is not arbitrary: **what the artist said
outranks every model** at saying what the image is — `artist_text` where stage
11 has written one, the raw `meta` fields otherwise. Below that, the
order flips with sprite size — florence2 names small sprites correctly more
often (0.435 vs 0.313), joycaption wins on large ones (0.313 vs 0.287). A small
model reads a small sprite; a big one reads a big one.

**And it runs once per variant family, not once per image.** 26.6% of the
signed corpus is a recolour of another row, and every facet in that schema
except the colour ones would come back identical. `groups.rep` names the member
that gets the call; the others read `variants.SHARED` through the
`image_facets` view, which is also what the `content_tags` view is built on, so
everything downstream sees inherited facets for free. The facets are *not*
copied onto the member: an `image_facts` row with source `attrs` keeps meaning
"what `attrs` computed for this image", so a re-run stays targetable and a family that later splits does not
leave a wrong answer behind. See `variants.not_inherited()` for the pending
clause and stage 2b for where the families come from.

**What it buys now (§ 14iy, 2026-10-14).** With the facets paused, the call
writes only `merged`, and the conditioning text (`nouns.captions`) reads
`merged` only on a row with no vector. On the subject the noun text beats it
by +0.087 (§ 14hu). On the owner's whole-caption cards for scene rows,
qwen3-vl alone is preferred over the merge given it, 20 of 28. Retiring the
stage is todo/141.
