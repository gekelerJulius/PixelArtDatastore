# § 14ix. A prefix captioner on the stored vector writes the relation words a text-only decoder cannot: on 2,000 held-out qwen3-vl rows verbs +0.056 [+0.044, +0.068] micro-F1, prepositions +0.046, counts +0.278, and the subject +0.046 [+0.007, +0.084]; it is level with the noun text on the subject and -0.042 [-0.081, +0.000] behind its teacher, at 39 img/s (2026-10-14)

todo/139's step 5, option 2's 50k-pair gate. § 14iw found relation words in
the vector by a per-word logistic, and this asks whether a decoder gets them
out in a sentence. `probes/prefix_caption.py all`, with the pipeline stopped,
took 1h40 of card.

## What was trained

Qwen3-0.6B with a LoRA (r 16 on q/k/v/o). A two-layer mapper turns the
1152-d `emb_image` vector into 8 soft tokens. The pixel facts (size, colours,
frames) and `nouns.text` (the subject head's noun plus the z-ranked nouns,
§ 14iu) ride beside them as plain text, and the LM writes the teacher's
caption. Two arms see identical rows:

* **prefix**: soft tokens plus the text.
* **text**: the text alone. This is the control. Anything prefix does not
  beat it on is fluent prose around the noun list, not the vector.

Each teacher (`merged`, `qwen3-vl`) had 50,000 gated live pairs, 2 epochs
(6,250 steps at batch 16), bf16, and a save on the 30-minute clock.
Held-out families were excluded from the fit, and so were the corpus ruler's
rows and the chip deck's images together with their families. Each arm
trained in 16-21 min at 97-98% card, 191-194 W, 9.0-9.6 GB peak.

Held-out loss per caption token:

| teacher | text | prefix |
|---|---|---|
| `merged` | 1.5533 | 1.4515 |
| `qwen3-vl` | 1.1122 | 0.9369 |

## Relation words, 2,000 held-out rows

The score is micro-F1 of the generated caption's words of each class against
the teacher's own caption on the same row (spaCy POS, lemmas). The other
columns are floors:

* **knn**: the caption of the nearest train row from another family
  (cos < 0.98), which is what a decoder could learn to copy.
* **nouns**: the noun text itself.
* **next row**: another row's teacher caption, i.e. what every caption shares.

The interval is a paired bootstrap over rows (1,000 resamples, seed 139).
**The label is the captioner's word**: nobody has graded a relation.

`qwen3-vl` (scene rows; a teacher caption has 10.4 of these words):

| class | knn | nouns | text | prefix | next row | prefix - text |
|---|---|---|---|---|---|---|
| verb | 0.495 | 0.008 | 0.550 | 0.606 | 0.391 | **+0.056 [+0.044, +0.068]** |
| preposition | 0.596 | 0.001 | 0.658 | 0.704 | 0.457 | **+0.046 [+0.034, +0.058]** |
| count | 0.197 | 0.000 | 0.065 | 0.343 | 0.022 | **+0.278 [+0.213, +0.337]** |
| noun | 0.331 | 0.133 | 0.388 | 0.468 | 0.121 | +0.080 [+0.071, +0.090] |

`merged` (18.7 of these words per caption):

| class | knn | nouns | text | prefix | next row | prefix - text |
|---|---|---|---|---|---|---|
| verb | 0.306 | 0.008 | 0.324 | 0.367 | 0.173 | **+0.043 [+0.031, +0.053]** |
| preposition | 0.390 | 0.000 | 0.407 | 0.430 | 0.291 | **+0.024 [+0.009, +0.039]** |
| count | 0.250 | 0.000 | 0.143 | 0.354 | 0.060 | **+0.212 [+0.175, +0.248]** |
| noun | 0.299 | 0.151 | 0.333 | 0.373 | 0.108 | +0.039 [+0.033, +0.045] |

Every lower bound is clear of zero, and prefix is above the neighbour copy in
every row. On `qwen3-vl` a verb gains 0.7x what a noun gains, a preposition
0.6x and a count 3.5x, the same order as § 14iw's logistic. The text arm is
*under* the neighbour copy on counts (0.065 against 0.197): the noun list
says "dog", not "two dogs". So the counts come from the vector, which matches
§ 14iw's largest increment.

## The subject: `bench.judged` on `--set corpus`

**The ruler is 546 rows, not 991.** `reject_gate:v5` retired 452 of the
1,000 `gt-corpus` rows on 2026-10-13, so 547 are live and 546 have every text.
The paired interval is about ±0.042 against § 14hs's ±0.035. The retired rows
were the hard ones, so every absolute number here sits above the same text's
number in § 14hu (the noun text 0.742 against 0.696). Compare within this
table only.

| text | subject [95%] | lexical | against `nouns` | against its text arm | against `qwen3-vl` |
|---|---|---|---|---|---|
| `qwen3-vl` (stored, the teacher) | 0.777 [0.739, 0.811] | 0.775 | +0.035 [-0.007, +0.077] | | |
| `merged` (stored, re-merged clean § 14hv) | 0.759 [0.721, 0.795] | 0.787 | +0.017 [-0.028, +0.059] | | -0.020 [-0.052, +0.009] |
| `nouns` (§ 14iu, a matmul) | 0.742 [0.703, 0.778] | 0.885 | | | -0.035 [-0.079, +0.005] |
| **qwen3-vl prefix** | **0.734 [0.695, 0.771]** | 0.692 | -0.007 [-0.051, +0.033] | **+0.046 [+0.007, +0.084]** | -0.042 [-0.081, +0.000] |
| qwen3-vl text | 0.689 [0.648, 0.727] | 0.701 | -0.053 [-0.095, -0.007] | | -0.088 [-0.126, -0.046] |
| merged prefix | 0.670 [0.629, 0.710] | 0.720 | -0.071 [-0.115, -0.027] | +0.015 [-0.024, +0.055] | -0.106 [-0.148, -0.064] |
| merged text | 0.656 [0.614, 0.696] | 0.725 | -0.086 [-0.132, -0.042] | | -0.121 [-0.165, -0.079] |

On the subject, a sentence from the vector is level with the noun list the
store already gives for a matmul. The text arm loses 0.053, so writing
fluently around the list costs the subject, and the vector pays it back.
`merged` is the worse teacher: its students lose the subject to the noun
text, and the soft tokens do not help them measurably (+0.015).

## Nouns on the chip deck

These are same-noun (present, absent) pairs on the owner's 5,729 chips on 717
images, ordered by "the caption names it": stored `merged` 0.643
[0.624, 0.664], merged prefix 0.616, merged text 0.607, qwen3-vl prefix 0.546
[0.537, 0.555], qwen3-vl text 0.548. All are far under the noun head's 0.825
(§ 14gv), as any caption is: a sentence names two or three things. **The
caption does not replace the noun text; it goes beside it**, and the deck's
bar ("must not fall under the head") is met by keeping the head's list.

## Rate

Generation is batched and greedy, up to 128 tokens:

| arm | img/s | card | live corpus (5,764,023) |
|---|---|---|---|
| qwen3-vl prefix | 39.0 | 97%, 168 W | 41.0 h |
| qwen3-vl text | 51.8 | 96%, 164 W | 30.9 h |
| merged prefix | 25.8 | 97%, 169 W | 62.0 h |

`caption-qwen3-vl` runs at 193 img/min (3.2 img/s), so the student is 12x its
teacher and reads no file. The 535k scene rows `caption-qwen3-vl` has pending
(7 days, `./status.py` today) would be 3.8 h. The teacher's own 902,291 live
captions are its training set at 18x this gate's.

## What it decides

The gate passes for the `qwen3-vl` teacher. A decoder gets relation words out
of the stored vector that the noun text cannot give it. It keeps the subject
at the noun text's rate, and it is 12x the VLM it learned from.

It does not show three things:

* **That the relations are right.** F1 against the teacher's word is
  agreement with qwen3-vl, not truth.
* **That the student equals its teacher.** -0.042 has an upper bound at zero,
  and 50k pairs is 5.5% of what the teacher has written.
* **That the generator needs the prose.**

Caveat leaning *against* prefix: the heads inside `nouns.text` were fitted on
`merged` rows that may sit in the held-out fifth, which flatters the text
arm's nouns there.

Next is the full-set run: the same probe on all 902k `qwen3-vl` captions
(~3 h an epoch at ~90 img/s). Its gate is a TOST against `qwen3-vl` on the
subject within the ruler's ±0.042, plus relation F1 against the teacher's own
held-out rows. If it holds, the scene backlog is hours, not a week.
