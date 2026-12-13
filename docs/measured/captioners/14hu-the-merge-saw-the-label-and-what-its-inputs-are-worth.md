# § 14hu. The stored `merged` on the eval rows was written with the label in its prompt; re-merged clean, one qwen3-vl call beats every merge and the vector's nouns beat the merge the backlog gets (2026-10-09)

todo/139, step 1 of the way forward: which of the merge's inputs does the
subject need? `probes/merge_ablate.py`, on `--set corpus` (997 rows with a
label, `bench.judged`, ±0.035). It found a leak first.

## The leak

`attrs.build_prompt` took every `captions` row that was not `merged`, and a
hand-written label is a `captions` row (`gt-corpus`, `gt-opus`, `gt-human`).
`gt-corpus` was stored at 20:22:30 on 2026-10-09 and **957 of the 994 stored
`merged` captions on those rows were written 20:22-20:31**, by the pipeline's
own `attrs`, with the subject in the prompt. The same holds for 519 `merged`
rows written after their `gt-opus` and 2 after `gt-human`: **1,476 rows
store-wide (1,214 live)**.

So every "`merged`" level and every "minus `merged`" interval measured on
these sets after the label was stored is circular:

* **§ 14hs and § 14ht**: `merged` 0.741 on `--set corpus` is the merge of a
  prompt that held the answer. Their differences against it (qwen3-vl -0.011,
  z-ranked nouns -0.036, subject + nouns -0.044) are withdrawn; the levels of
  every *other* text in those tables stand, and so do the judge's agreement
  with a person, its floor, and the one-word table (the teacher's labels were
  fitted outside the eval families, and the eval-row teacher noun is read off
  the contaminated caption, so 0.546 for "the teacher" is an upper bound).
* **§ 14hr** on `--set opus`: all 257 stored `merged` rows it read were written
  after `gt-opus`. Same withdrawal.
* Older merged-versus-captioner numbers on `--set opus` predate nothing we can
  date from here; treat any `merged` level on a labelled row as suspect until
  the row is re-merged.

Fixed in the function: `build_prompt` now skips `gt-%`
(`tests/test_attrs.py`). The 1,476 rows are not yet re-merged.

## The ablation, clean

Each arm re-merges the 1,000 rows with `build_prompt` as the stage sends it,
labels excluded and some captioners left out. Nothing was written to the
store. Merges ran at 148-230 calls/min with the card at 86-93% and 179-188 W
(prompt 2,642-4,142 chars); the judge at 279 calls/min, 64%, 129 W.

| text (first 12 words) | names the subject [95%] | lexical | floor |
|---|---|---|---|
| **qwen3-vl alone, as stored** | **0.728 [0.699, 0.756]** | 0.748 | 0.043 |
| subject head's noun + z-ranked nouns (a matmul) | 0.696 [0.666, 0.725] | 0.861 | 0.037 |
| merge, all sources | 0.693 [0.663, 0.722] | 0.748 | 0.037 |
| merge, qwen3-vl + artist's words | 0.690 [0.660, 0.719] | 0.729 | 0.040 |
| **merge, no qwen3-vl (what the backlog gets)** | **0.609 [0.578, 0.639]** | 0.672 | 0.033 |
| merge, no qwen3-vl, no wd-tagger | 0.575 [0.543, 0.606] | 0.637 | 0.030 |
| wd-tagger alone | 0.532 | | |
| florence2 alone | 0.510 | | |
| merge, no qwen3-vl, no florence2 | 0.508 [0.476, 0.539] | 0.548 | 0.033 |
| merge, artist's words only | 0.372 [0.342, 0.403] | 0.391 | 0.013 |
| artist's words + the nouns, no call | 0.638 [0.607, 0.668] | 0.788 | 0.040 |
| artist's words as stored, no call (983 rows) | 0.361 [0.331, 0.392] | 0.339 | 0.017 |
| (stored `merged`, label in its prompt) | 0.741 [0.712, 0.768] | 0.831 | 0.037 |

Paired, on shared rows:

| | difference [95%] |
|---|---|
| merge, all sources - qwen3-vl alone | -0.035 [-0.057, -0.013] |
| merge, qwen3-vl + artist - qwen3-vl alone | -0.038 [-0.058, -0.018] |
| merge, no qwen3-vl - qwen3-vl alone | -0.119 [-0.153, -0.082] |
| subject + z nouns - qwen3-vl alone | -0.032 [-0.066, +0.003] |
| **subject + z nouns - merge, no qwen3-vl** | **+0.087 [+0.050, +0.122]** |
| artist's words + nouns - merge, no qwen3-vl | +0.029 [-0.006, +0.067] |
| artist's words, no call - merge, no qwen3-vl | -0.248 [-0.286, -0.212] |
| z-ranked top 12 - merge, no qwen3-vl | +0.082 [+0.047, +0.121] |
| no florence2 - merge, no qwen3-vl | -0.101 [-0.134, -0.068] |
| no wd-tagger - merge, no qwen3-vl | -0.034 [-0.059, -0.008] |
| artist's words only - merge, no qwen3-vl | -0.237 [-0.273, -0.202] |

* **The merge loses the subject it is handed.** With qwen3-vl in the prompt it
  is 0.035-0.038 *under* qwen3-vl's own first 12 words, and florence2 and
  wd-tagger add nothing beside it (0.693 against 0.690). § 12b's "+0.111 over
  its inputs" was a lexical score on `--set opus`.
* **Without qwen3-vl the merge is a 0.61 text**, and that is what `attrs`
  writes for the backlog: qwen3-vl is on 228k rows and was on 22 of these
  1,000 before they were drawn. florence2 is worth 0.10 of it and wd-tagger
  0.03; the artist's words alone are 0.37.
* **The stored vector beats that merge on the subject**, +0.087 [+0.050,
  +0.122], for a matmul against 0.26-0.4 s of card per row, and is within
  0.066 of one qwen3-vl call. The judge is a lower bound on a list (§ 14ht),
  so this is the conservative reading.
* **The artist's words do not belong in front.** They are on 986 rows
  (median 5 words) and name the subject on 0.36; put before the nouns they
  cost 0.058 of the 12-word read. They are a second field, not a prefix.
* **What this does not say.** The ruler reads the subject. What the merge
  adds is the artist's proper nouns and the facets in prose; the owner's deck
  (`/ab?deck=caption`, 150 gated scene rows: qwen3-vl against today's merge,
  and against the merge given qwen3-vl) reads the whole caption.

## What it implies corpus-wide

`attrs` is 3.09M pending at ~34 days for a caption that names the subject
less often than the nouns already in the store. Prose is read by the scene
model only: ~0.90M gated scene rows, which at qwen3-vl's ~200 img/min
(§ 14f) is ~3 days of card for a better subject than the merge writes, and
no florence2 or wd-tagger pass is needed first. There is no qwen3-vl stage in
`pipeline.STAGES` today; `pad caption` is the manual pass.

## Scene rows first

Until that is decided the lane order is unchanged, but `attrs` and
`artist-focus` now take scene rows first (entry 132's second key):
`images.scene_p` (revision 0017, written by `bg.scene_score`), a partial
index keyed `(-scene_p), id` under each stage's predicate, and the gate in
the runner. The selection it replaces was 9.30 s a chunk (an index scan of
3,094,067 pending rows and a top-N sort); as an EXISTS on the fact it was
23.4 s. On the index it is a walk with no sort node:
**0.64 ms for `attrs` and 0.48 ms for `artist-focus`** at 64 rows (`EXPLAIN
ANALYZE` on the statements the runners build, pipeline stopped). The two
indexes are 95 and 93 MB. `reject_p` as a third key is not in.

