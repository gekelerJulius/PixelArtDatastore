# § 14iz. The prefix captioner on all 905k `qwen3-vl` captions is not equivalent to its teacher on the subject (-0.037 [-0.077, +0.004] against a ±0.042 bar); 18x the pairs moved held loss 0.937 → 0.745 and counts +0.069, and the subject +0.005 - every text off the vector sits at 0.734-0.742 against qwen3-vl's 0.777 (2026-10-14)

todo/139's step 6: § 14ix's probe on every gated live `qwen3-vl` caption.
`probes/prefix_caption.py full --full`, with the pipeline stopped.

## What ran

The probe, mapper, LoRA and text are § 14ix's. The data changed:

* 908,644 gated live `qwen3-vl` captions that have a vector (the data build
  took 332 s on the CPU).
* 905,072 train rows: everything except the 2,000 held rows' families, the
  corpus ruler's 547 rows and the chip deck's 717 images with their families.
* 1 epoch, 56,567 steps at batch 16, in 2.58 h at 97.6 img/s. The card ran
  at 98%, 194 W, 9.2 GB peak.
* Saved on the 30-minute clock (`last.pt`, plus `best.pt` on each held-loss
  improvement).

Held-out loss per caption token:

| step | 11,055 | 22,147 | 33,232 | 44,299 | 56,567 |
|---|---|---|---|---|---|
| held loss | 0.9109 | 0.8368 | 0.7898 | 0.7567 | **0.7448** |

The 50k gate ended at 0.9369. Loss was still falling at the end of the
epoch.

## Relation words: 1,985 held-out rows, against the 50k student

These are the rows both runs wrote. The paired bootstrap and seed are
§ 14ix's.

| class | knn | nouns | full | 50k | next row | full - 50k |
|---|---|---|---|---|---|---|
| verb | 0.520 | 0.008 | 0.612 | 0.605 | 0.380 | +0.007 [-0.005, +0.018] |
| preposition | 0.628 | 0.001 | 0.705 | 0.704 | 0.447 | +0.001 [-0.010, +0.013] |
| count | 0.236 | 0.000 | 0.415 | 0.346 | 0.021 | **+0.069 [+0.020, +0.114]** |
| noun | 0.388 | 0.132 | 0.498 | 0.468 | 0.118 | **+0.030 [+0.021, +0.038]** |

The relation half of the bar holds: nothing fell. Verbs and prepositions
did not move either, so 18x the pairs bought counts and nouns. The label is
still the teacher's word (§ 14ix).

## The subject: `bench.judged` on `--set corpus`, 546 rows

| text | subject [95%] | against `qwen3-vl` | against `nouns` | against the 50k student |
|---|---|---|---|---|
| `qwen3-vl` (stored, the teacher) | 0.777 [0.739, 0.811] | | +0.035 [-0.009, +0.077] | +0.042 [+0.000, +0.082] |
| `merged` (stored) | 0.759 [0.721, 0.795] | -0.020 [-0.050, +0.011] | +0.017 [-0.026, +0.059] | +0.020 [-0.022, +0.061] |
| `nouns` (§ 14iu) | 0.742 [0.703, 0.778] | -0.035 [-0.075, +0.005] | | +0.007 [-0.038, +0.053] |
| **full student** | **0.740 [0.701, 0.776]** | **-0.037 [-0.077, +0.004]** | -0.002 [-0.042, +0.042] | +0.005 [-0.027, +0.040] |
| 50k student | 0.734 [0.695, 0.771] | -0.042 [-0.082, -0.002] | -0.007 [-0.053, +0.038] | |

**The TOST fails.** The 95% interval against the teacher reaches -0.077,
past -0.042. The point estimate is a 0.037 loss, about the width of the
ruler, so this is not a blind test reading zero: the student is most likely
behind. It is level with the noun text, the 50k student and itself.

The cause is visible in the table. Every text read off the stored vector
lands at 0.734-0.742: the noun text (a matmul), the 50k student and the
full student. A held loss that fell by a fifth moved the subject by +0.005.
**The subject's ceiling is what SigLIP2's vector holds, not the decoder's
data.** The teacher read the pixels. Another epoch or a bigger LM will not
close the gap; a different input would (e.g. the image tower's patch
tokens instead of one pooled vector), and that is not a decoder change.

## Nouns and rate

* **Chip deck:** 0.545 [0.536, 0.555], the same as the 50k student's 0.546.
  It stays beside the noun head (0.825), not in place of it.
* **Generation:** 41.96 img/s, card 97%, 166 W. That is 13x
  `caption-qwen3-vl` (193 img/min). The scene backlog (526,912) would take
  3.5 h against 46 h, and the live corpus 38.2 h.
* **The judge:** 804 calls at 294/min, card 60%. The judge is llama-swap's;
  its rate is not this probe's.

## What it decides

On its own written bar, the student does not replace `caption-qwen3-vl`.
Bought instead, the scene backlog's paragraphs would cost about 0.037 of the
subject (up to 0.077) for 42 h of card saved, and would add the counts and
relations § 14ix found. That is a trade, not an equivalence, and the owner
decides it. Three readings bear on it:

* **The subject is not where a scene paragraph's value lies.** The owner's
  whole-caption cards (§ 14iy) are the ruler for that, and they have not
  read a student.
* **Relation F1 is agreement with qwen3-vl,** not graded truth.
* **The run ruled something out:** waiting for more teacher captions to
  train on will not close the subject gap.

## The owner's cards (2026-10-16)

On 81 of the 149 `ab:student` cards, stored qwen3-vl won 49, the student 24,
and 8 were ties. The student's share of the decided is **0.33 [0.22, 0.45]**.
The upper bound is under 0.5, so on the whole caption the student is worse
than its teacher, not level with it. To reach the 0.4 bar it would have had
to win 45 of the 68 cards left, against the 0.33 it has won so far. The deck
was closed there (`probes/prefix_caption.py picks`). The owner's read of the
cards: the student was often close, but missed small details or was less
precise. **The swap is not booked.**
