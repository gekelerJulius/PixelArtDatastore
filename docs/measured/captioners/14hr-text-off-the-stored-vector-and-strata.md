# § 14hr. Text off the stored vector, and Strata as a captioner: the noun head's twelve nouns name the subject as often as qwen3-vl, in no order; a neighbour's caption is florence2; Strata ties qwen3-vl at a sixth of its rate (2026-10-09)

todo/139 asks whether the captioners can be skipped for the stored SigLIP2
vector. Three cheap gates, all on `bench caption --set opus`: the 377 live
rows whose subject was written by looking at the image (375 `gt-opus`, which
Opus wrote 25 to a montage sheet, and 2 `gt-human`; entry 137's "866" predates
the retirements). The score is `bench.subject_hit` in the first 12 words. It
is lexical: "rat" does not hit "mouse", and labels such as "making" or "ui
bar" cannot be hit at all, so read differences between texts, not levels.

## The vector alone (`probes/vector_text.py`, no card)

Stored captions cover 69% of the draw, so each row is paired with `merged` on
the rows both have.

| text | subj@12 | minus `merged`, paired [95%] | n |
|---|---|---|---|
| `merged` | 0.595 | | 247 |
| qwen3-vl | 0.538 | -0.055 [-0.102, -0.004] | 236 |
| noun head, top 12 | 0.528 | -0.026 [-0.097, +0.040] | 227 |
| noun head, top 12, per-noun z | 0.525 | -0.018 [-0.084, +0.048] | 227 |
| noun head, top 5 | 0.390 | -0.172 [-0.251, -0.101] | 227 |
| noun head, top 3 | 0.302 | -0.251 [-0.322, -0.176] | 227 |
| noun head, top 1 | 0.144 | -0.432 [-0.498, -0.361] | 227 |
| noun head, top 1, per-noun z | 0.179 | -0.419 [-0.493, -0.348] | 227 |
| nearest `merged` neighbour's caption | 0.379 | -0.151 [-0.212, -0.094] | 245 |
| the same, neighbours at cos >= 0.98 skipped | 0.384 | -0.143 [-0.200, -0.086] | 245 |
| florence2 | 0.381 | -0.215 [-0.271, -0.154] | 247 |
| wd-tagger | 0.259 | -0.336 [-0.409, -0.259] | 247 |

The head is the linear P(yes) head (`scratchpad/content_distill.npz`,
`vlm_W`); the 18 draw rows it was fitted on are dropped. The neighbour pool is
200,000 of the 616k `merged` rows in md5 order, variant-group mates excluded.

* **The subject is in the vector.** Twelve nouns hit as often as qwen3-vl's
  first twelve words and well above florence2's. The entry-137 TOST at ±0.03
  is **not** passed (lower bound -0.097 or -0.084): 227 rows cannot resolve
  ±0.03, so this is "not shown different", not "equivalent".
* **The order is not.** The top noun is the subject on 14-18% of rows. Raw
  logits rank by base rate (`shirt eye ear body outfit` for a mouse);
  standardising each noun over the pool fixes the list to the eye (`mouse
  ratfolk rat rodent sheet`; `brim cowboy miner hat beard`) and moves top-1 by
  +0.035. Picking the subject from the list is the open part, and it is a
  text problem.
* **Copying the nearest captioned neighbour is florence2, not `merged`.**
  Ruled out as the fallback text; it stands as a floor under a decoder trained
  on the same pairs.

## Strata (`probes/strata_caption.py`, card)

Swift-1.5 Qwen3.8-Flash-Next IQ2_XS on `:8085`, pipeline stopped, bare
`caption.PROMPT`, thinking off, one request at a time.

| | subj@12 | Strata minus it, paired [95%] | n |
|---|---|---|---|
| Strata | 0.504 | | 371 |
| `merged` | 0.595 | -0.061 [-0.117, -0.004] | 247 |
| qwen3-vl | 0.538 | -0.008 [-0.068, +0.047] | 236 |
| florence2 | 0.381 | +0.154 [+0.093, +0.215] | 247 |

371 images in 680.1s = **32.7 img/min, card 95% util, 126W, 11.7 GB** against
qwen3-vl's ~200 img/min: 6x the cost per caption, and 4,500 h corpus-wide.
With thinking on (50 rows, `probes/strata_think.py`) it is 5.7 img/min at
~650 tokens an answer and 0.58 / 0.58 / 0.58 for thinking, not thinking and
qwen3-vl: +0.000 [-0.100, +0.120].

So on subject naming Strata is not shown better than the teacher already
resident (bound ±0.07, half of what the merge is worth over its inputs,
+0.111 § 12b). The captions read alike; Strata's are longer (32 words against
21) and it does not return `logprobs`, so it cannot give the P(yes) labels the
noun heads were distilled from (§ 14gg). What this ruler cannot see is the
part of a caption the vector lacks - relations, counts, facing, lettering -
and that is where a 125B model could still earn a teacher's place; it needs a
read by a person, not this score.
