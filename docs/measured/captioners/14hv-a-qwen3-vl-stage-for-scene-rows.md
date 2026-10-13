# § 14hv. The label-contaminated merges are redone, and scene rows get one qwen3-vl call ahead of every other captioner (2026-10-10)

todo/139, after § 14hu. Three things, in the order they were done.

## The 1,214 live contaminated rows are re-merged

`probes/remerge_leak.py`: `attrs.run(redo=True)` over every row whose
`merged` was written after a `gt-%` caption. **1,214 re-merged, 0 failed, 144
rows/min, card 92%, 186 W.** The other 262 of § 14hu's 1,476 are retired rows
or have no tagger stamp, which `redo` does not reach; their `merged` still
holds the label, and no bench reads a retired row.

On the eval's scene rows the stored `merged` now reads 0.704 where the same
merge re-run in the probe reads 0.698 (below), so it is the clean merge again
- with qwen3-vl in its prompt, because § 14hs captioned these rows.

## The reading holds on the rows the stage would caption

§ 14hu's table is all 997 rows; a paragraph has one reader, the scene model.
`probes/merge_ablate.py scene`, the 205 gated rows with P(scene) >= 0.5:

| text (first 12 words) | names the subject [95%] | minus the merge the backlog gets |
|---|---|---|
| qwen3-vl alone | 0.707 [0.640, 0.769] | **+0.117 [+0.044, +0.190]** |
| stored `merged`, re-merged | 0.704 [0.637, 0.766] | +0.113 [+0.034, +0.187] |
| merge, all sources | 0.698 [0.630, 0.760] | +0.107 [+0.029, +0.176] |
| subject head's noun + z-ranked nouns | 0.683 [0.614, 0.746] | +0.093 [+0.015, +0.171] |
| merge, no qwen3-vl | 0.590 [0.520, 0.658] | |

Same order and the same sizes as on all rows, at a fifth of the n: one call
is 0.12 over today's merge, and a merge on top of it adds nothing.

The owner's deck, which reads the whole caption, is 22 rows in
(`probes/merge_ablate.py picks`): qwen3-vl over today's merge 6 of 9 decided
[0.30, 0.93], 2 ties; qwen3-vl over the merge that was given it **8 of 8
[0.63, 1.00]**, 3 ties. The first is not a result yet. Neither outcome argues
against the stage: if the merge wins on prose it still needs this call in its
prompt (0.693 with it, 0.609 without). What the deck decides is whether
`attrs` runs on these rows afterwards.

## The stage

`caption-qwen3-vl`: gated live rows with `scene_p >= 0.5` and no
`cap_qwen_at`, likeliest scene first, first in the GPU lane. Revision 0018
adds the stamp (copied from the 228k captions `pad caption` had written), puts
`scene_p` on the rows 0017 skipped, and builds the pending index keyed
`(-scene_p), id` (47 MB). A failed request leaves its row pending and eight in
a row raise, as `attrs`.

`probes/qwen_stage.py run`, the stage's own runner, pipeline stopped:

* selection: an index walk, no sort, **1.7 ms** for 256 rows;
* **768 rows in 239 s = 193 img/min, card 92%, 183 W**;
* **1,514,012 pending = 5.4 days.** § 14hu said ~0.90M and ~3 days: that was
  the scene share of `attrs`' backlog, which leaves out scene rows `attrs`
  has already merged and the variant-family members `attrs` skips.

The GPU lane is strict priority, so florence2 (78 h), the tagger (22 h),
`align` and `attrs` wait those 5.4 days. That is the trade: none of them
changes what the scene model reads, and `embed-image` still fits beside the
LLM or the lane falls through to it (`pipeline.fits`).

Not decided here: whether `attrs` stays a stage for scene rows (the deck),
and rows `pad bg --scene` has not scored - the fact was written once, on
2026-09-30, so an image ingested since is not pending for this stage until
that pass is re-run.

## In the pipeline: the trickle cost a swap per chunk

Standalone is not the lane. `embed-image` is ahead of the stage and the
scrapers feed it ~350-380 images/min, so it passed `MIN_BATCH` after every
qwen3-vl chunk and took the card back: unload the LLM, load SigLIP2 for ~700
images, load the LLM again. Six cycles in `logs/pad-pipeline.log` (00:46-00:55,
2026-10-10) are 256 rows per 106-129 s, **~130 img/min against 193**, with the
card at 75% and 160 W. `BATCH_FLOOR["embed-image"] = 8192` makes that one wake
every ~21 minutes: the next three chunks were 768 rows in 211 s, **218
img/min, 82% and 185 W**. The floor's probe is 5 ms. A fresh image waits up
to ~21 minutes for its vector while an LLM stage holds the lane, and the same
when none does - the floor is not conditional on that.

## The owner's reading of the deck, and the second pair dropped (2026-10-10)

At 36 cards a pair: qwen3-vl against today's merge 16 / 14 / 6 ties, 0.53
[0.34, 0.72] of the decided; against the merge given qwen3-vl 20 / 8 / 8, 0.71
[0.51, 0.87] (`probes/merge_ablate.py picks`). The owner's note on what the
texts are: one is long and often has whole parts made up, the two short ones
say the same thing in different sentences. On the deck's 150 cards the long one
is today's merge (median 52 words, no image in its prompt), qwen3-vl is 19 and
the merge given qwen3-vl 31, which is qwen3-vl reworded plus the row's size and
colour count. So the second pair asks for a pick between two wordings, and the
judge already has the merge 0.038 under its input (§ 14hu): its 114 unanswered
cards are out of `deck.json` (answered rows stay, for the undo). The first
pair is the open one, and it is length against invention, which a pick
conflates: undecided on 30 cards.

**1,691,066 gated live rows have no `scene_p`** (19% of the gated pool, all
with a vector, ids from 20,131,566): `bg.scene_score` is a manual pass last run
2026-09-30, so this stage does not see them.
