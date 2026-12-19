# § 14ht. A subject head on the stored vector equals its teacher (0.551 against 0.546), no one-word reading of `merged` passes 0.60 against the caption's 0.741, and the judge is not monotone on lists (2026-10-09)

todo/139 step 2. § 14hs left the noun head's z-ranked top 12 at 0.703 and its
top noun at 0.434, so the gap was the order, and the label for an order is
free: the head noun of `merged`'s first noun phrase that is one of the 2,000
vocabulary nouns. `probes/subject_head.py`, scored with `bench.judged` on
`--set corpus` (997 rows with a label and a vector, ±0.035).

## The fit

269,388 gated live `merged` captions outside the eval rows and every variant
group an eval row belongs to; 264,959 with a vector and a vocabulary subject,
1,824 of the 2,000 nouns used. Softmax on the standardised 1152-d vector,
8 epochs of AdamW, 5% held out. Agreement with the teacher on held-out rows:
**linear top-1 0.419, top-3 0.633; MLP (2048) 0.427 / 0.635**. Both flat from
epoch 2, so neither rows nor capacity is the limit. The commonest labels are
`screenshot` 4.9%, `man` 3.1%, `girl` 2.8%, `woman` 2.7%, `hair` 2.3%.

## One word against the hand-written subject

Paired against the best one-word text, on shared rows:

| text | names the subject [95%] | lexical | floor | minus the LLM's pick [95%] |
|---|---|---|---|---|
| text LLM picks one of the caption's vocabulary nouns | 0.597 [0.565, 0.627] | 0.634 | 0.037 | |
| text LLM names `merged`'s subject, free, 1-3 words | 0.582 [0.551, 0.613] | 0.772 | 0.020 | -0.013 [-0.048, +0.021] |
| `merged`'s first vocabulary noun, containers skipped | 0.570 [0.539, 0.601] | 0.597 | 0.044 | |
| `merged`'s first vocabulary noun (**the teacher**) | 0.546 [0.514, 0.577] | 0.602 | 0.044 | -0.051 [-0.078, -0.023] |
| **subject head, linear, top 1** | **0.551 [0.519, 0.582]** | 0.574 | 0.033 | -0.043 [-0.077, -0.008] |
| subject head, MLP, top 1 | 0.528 [0.496, 0.559] | 0.560 | 0.037 | |
| text LLM picks one of the z-ranked top 12, no image | 0.460 [0.429, 0.492] | 0.431 | 0.020 | |
| noun head, z-ranked top 1 | 0.432 [0.401, 0.464] | 0.414 | 0.010 | -0.163 [-0.200, -0.126] |

("containers" are `screenshot`, `sheet`, `panel` and 27 more: what a caption
is *of*. Its paired difference against the teacher was not run.)

* **The student is its teacher.** 0.551 against 0.546, reading only the
  stored vector. It is +0.12 over the z-ranked top noun.
* **The label is the ceiling, and the ceiling is low.** Nothing that reduces
  `merged` to a word or three passes 0.60, including the LLM that reads the
  whole caption and is free to write what it likes. The 12-word caption scores
  0.741 because it has twelve words to hit a label that lists alternates.
  **So "top 1 within ±0.035 of 0.741" was never a one-word bar**; the entry
  set it and it is withdrawn here. The fair one-word reference is 0.597, and
  the head is -0.043 [-0.077, -0.008] under it.
* **The entry's fallback is dead.** A text LLM choosing among the 12 nouns
  without the image adds +0.03 to the top noun and is 0.09 under the head.
* **A cleaner label is worth at most +0.05** (the LLM's pick over the first
  noun, +0.051 [+0.023, +0.078]) and costs a text call per row: 265k calls is
  ~15 h of card at the 292/min measured here.

## As the text the sprite model reads

| text (first 12 words) | names the subject | lexical | floor | minus `merged` [95%] |
|---|---|---|---|---|
| `merged` | 0.741 [0.712, 0.768] | 0.831 | 0.037 | |
| head's subject, then the z-ranked nouns | 0.696 [0.666, 0.725] | 0.861 | 0.037 | -0.044 [-0.080, -0.008] |
| z-ranked top 12 nouns | 0.691 [0.661, 0.720] | 0.822 | 0.027 | -0.049 [-0.086, -0.014] |

Putting the subject first moves the judged score by nothing. The nouns read
-0.049 here against § 14hs's -0.036: the z statistics come from this fit's
gated pool, and no row is dropped (997 rows against 955), so the two are not
the same text. Read both as "0.04 to 0.05 under `merged`, at most 0.09".

## The judge is not monotone on lists

The linear head's top 3 score **0.431** against its own top 1's 0.551, with
the top noun still first: on 997 rows, 238 went from yes to no when two nouns
were added and 119 the other way. The judge names *the* main thing a text
describes and compares that, so on a list it picks one. The lexical hit moves
the other way (0.574 to 0.791) because any match counts.

So on a list the judged rate is a **lower bound** and the lexical hit an
upper one, and they bracket the truth: for the subject-plus-nouns text that is
-0.044 judged and +0.030 lexical against `merged`. This is a limit of § 14hs's
ruler that § 14hs did not state. It does not touch caption against caption.

## The backlog that is owed prose

Only the scene model reads a paragraph (`docs/generation/conditioning-text.md`).
On a 1-in-50 sample of the gated rows pending `attrs` (63,063 sampled, so
3.15M), 56,280 carry a `bg:scene` fact and **28.5% [28.2, 28.9] have P(scene)
>= 0.5**; 17.4% at >= 0.9. That is **~0.90M rows owed prose, not 3.15M: ~10
days of the 34**. P(scene) is the background head's reading, used here as a
proxy for "a scene-model row"; nothing has defined that set yet. Across the
gated corpus 23% of rows with the fact are scenes, and 6.7% of those have
`merged`.

## Cost and card

4,876 + 1,640 + 1,579 judge calls at 267 / 185 / 292 per minute, card 55-59%
and 115-122 W with the pipeline stopped: the judge does not saturate the card
and none of these is a ceiling. The fit is 5 minutes of parse and 2 of
training on 12 idle cores. Applying the head is one 1152 x 2000 matmul per row.

## Not measured

Whether the generator cares: one word at 0.55 with 12 nouns behind it against
a sentence at 0.74 is a question for build step 3's ablation. Relations,
counts and facing are still outside the ruler.
