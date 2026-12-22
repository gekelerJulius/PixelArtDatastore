# § 14iy. What the GPU lane's backlog buys: `attrs`' `merged` has no reader on a row with a vector, florence2's one real reader is `attrs`, and on the owner's whole-caption cards qwen3-vl alone beats the merge given it, 20 of 28 decided, 0.71 [0.51, 0.87] (2026-10-14)

Read with the pipeline stopped for todo/139's full-set run. Counts:
`probes/backlog_readers.py`. Owner's cards: `probes/merge_ablate.py picks`.
Readers: a grep of `pad/` for each stage's output.

## The backlog

Every count is gated and live. The scene column is `scene_p >= 0.5`; only
the scene model reads a paragraph (`conditioning-text.md`).

| stage | pending | of it scene | rate | card |
|---|---|---|---|---|
| `attrs` | 1,892,370 | 586,732 (31.0%) | 62-127 calls/min (todo/139) | **10-21 days** |
| `caption-florence2` | 2,402,885 | 490,725 (20.4%) | 10.3 rows/s (§ 14ij) | **65 h** |
| `caption-qwen3-vl` | 526,912 | all | 193 img/min (§ 14hv) | 46 h |
| `caption-wd-tagger` | 2,999,112 | 606,582 (20.2%) | 57.4 img/s (§ 14hq) | 14.5 h |
| `align` | 2,033,701 | 878,166 (43.2%) | 248 img/s | 2.3 h |
| `artist-focus` | 1,885,118 | 562,190 (29.8%) | one call per distinct text | not measured |
| `neighbours` | 97,901 | 13,612 | | small |

`attrs` is at least two thirds of the lane's remaining days.

## Who reads each output

* **`merged` (`attrs`).** `nouns.captions`, the conditioning text, takes
  `qwen3-vl`, else the noun text off the stored vector, else `merged`. It
  reaches `merged` only on a row with no vector, and `embed-image` has none
  pending. Its other readers are `pad embed text`, which runs on demand,
  `variants.captions` (one browse panel) and the label deck's display. The
  facet fields have been paused since § 12d, so the call writes nothing
  else. On the subject the noun text beats it by +0.087 [+0.050, +0.122]
  (§ 14hu).
* **florence2.** Its one real reader is the `attrs` prompt, where it is worth
  0.10 of the merge the backlog gets (§ 14hu). It also feeds `align`, one
  `agree:florence2` feature in `verify`, and the label cards' proposals.
  `browse_label` already skips rows whose only proposals are florence2 and
  wd-tagger.
* **wd-tagger.** Its readers are `ingest.sync_tags` → `image_tags` →
  `content_tags` (browse tag filters, `verify`), and the frozen scene head's
  weak labels (a refit would need them). `artist-focus` and `attrs` pend on
  `cap_wd_at IS NOT NULL`, so the tagger is in front of both. The noun head
  beats it on the chip deck, 0.825 pair AUC against 0.726 (§ 14gv).
* **`artist-focus`** (text only, no image). Its readers are the `attrs`
  prompt, `align`'s `artist` source, and the embedder fine-tune's pairs
  (`finetune.py`). These are the artist's own words, the best source any
  ruler here has measured.
* **`align`.** It flags rows for `neighbours`, sets `attrs`' trust, orders
  `groups.rep`'s election (`variants.py`) and feeds browse sorts. It is cheap.
* **`neighbours`.** Its one reader is `attrs`.

## The owner's whole-caption cards

`/ab?deck=caption` asks for the better whole caption, not the subject, on
gated scene rows (`probes/merge_ablate.py deck`, sides blind and shuffled).
84 cards were judged on 2026-10-10.

| pair | picks | tie | qwen3-vl of the decided |
|---|---|---|---|
| stored `qwen3-vl` vs the merge the backlog gets (no qwen3-vl) | 40 : 32 | 12 | 0.56 [0.43, 0.67] |
| stored `qwen3-vl` vs the merge given qwen3-vl + the artist | 20 : 8 | 8 | **0.71 [0.51, 0.87]** |

What the cards show:

* **A merge on top of qwen3-vl makes the caption worse.** The lower bound is
  0.51, which only just clears a coin.
* **Against today's merge, qwen3-vl is level or better.** The interval spans
  0.5, so this is no win, and no loss either. With § 14hv's +0.117 on the
  subject, nothing on a scene row argues for the merge.

This is one person, 36 cards on the second pair, and scene rows only.

## What it decides

On the subject and on the owner's whole-caption read, `attrs` writes a text
that is worse than what the row already has, or that nothing reads:

* **Sprite rows** (1.31M of its backlog): no reader.
* **Scene rows:** qwen3-vl alone is preferred.

The cuts are entries 141-143. This section measures no correctness beyond the
subject and the owner's preference. What a merge might buy in poses or
facing is unmeasured, and nothing reads it on a sprite row.
