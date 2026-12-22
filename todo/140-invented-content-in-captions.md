# 140. Invented content in captions: a measure, then ways to lower it

* **Status quo** — no stage measures whether a caption says things the image
  does not show. A first reading by a judge (§ 14hx): the merge `attrs`
  wrote for the backlog (retired 2026-10-16, done/141) carries 1.17 nouns per caption the judge cannot
  find, and 0.640 [0.609, 0.670] of those captions carry at least one;
  qwen3-vl alone 0.16 and 0.135. The judge is qwen3-vl itself, its
  false-alarm rate on present nouns is 0.090 against the owner (§ 14fr), and
  it reads nouns only. Owner, 2026-10-10: invented content counts against a
  caption; for training a generator, less and correct beats more and wrong;
  a slow, high-quality method is acceptable if it only has to label samples
  for a student.
* **Improvement** — in order, each gated by the one before:
  1. **The truth.** The owner answers chips dealt from the captions' own
     nouns, on the existing chip card, stratified by arm and by the judge's
     P(yes) so the absent side is not starved. Yardstick: invention rate per
     captioner with an interval over images, and each automatic scorer's
     recall of the owner's "no" at a stated false-alarm rate, on rows the
     scorer's own model did not write.
  2. **Filter, the cheap fix.** Drop the nouns (and the sentences holding
     them) a scorer rejects. Candidates, all on that deck: the qwen3-vl
     yes/no (41.7 req/s), the noun head on the stored vector (a matmul,
     0.825 pair AUC on § 14gv's chips), captioner agreement (§ 2e), and
     their blend. Yardstick: invented nouns per caption after the filter
     against true nouns lost, on the owner's chips.
  3. **Prompt.** qwen3-vl's caption prompt with "only what is visible, no
     guesses"; and the merge either retired on prose or told to add nothing
     its inputs do not share (retired outright, 2026-10-16). Yardstick: 1's rate, with `bench.judged`'s
     subject score held within its ±0.035.
  4. **A slow teacher and a student.** If 2 and 3 leave a rate the owner
     will not train on: caption, verify every claim, rewrite without the
     rejected ones, on tens of thousands of rows, then fine-tune the
     captioner (done/7 was superseded by 142's 4B) or a head on those. Booked only after 1 says how
     far the cheap fixes fall short.
* **Measured, 2026-10-11 (§ 14hy)** — 1-3 are read on 783 owner chips. The
  judge is an ordering only (0.377 of the owner's absent nouns, AUC 0.837);
  no prompt lowers invention per noun (~0.20-0.25, long captions 0.34-0.37);
  the filter does: head + 4 x judge cut at 0.80 of present nouns, rewritten
  by qwen3-vl, 0.199 -> 0.121 on stored qwen3-vl and 0.218 -> 0.136 on merge
  + image, for 0.05-0.07 of the present nouns. **Next, in the owner's order
  (2026-10-11):** (a) more chips on the trimmed deck, the filter arms' new
  nouns first, so the filter rows stop leaning on a cut placed on the same
  chips; (b) cleaner data first - refit the reject and medium models (10M
  live rows, losing some is fine; a 32-colour hard rule is not the way,
  § 14hz); (c) the noun head made as good as it can be, since it is half the
  cut and 0.78 alone; then the filter again with it, and 4 only if 0.12 is
  still too much.
  For (b), § 14ia: palette-use columns add nothing to either gate, and the
  scalars already stored do not either (+0.0012 complete-case; the +0.0089
  first read was § 14fa's missing-value leak) - no medium refit. For (c),
  § 14ib: a noun chain loses to the head as stored on both rulers (same noun
  -0.013 with a true noun committed; within an image -0.013 at beam 3), and
  shifting the head's biases to the caption rate costs the list 0.032.
  § 14ic: a re-read that comes from the image loses too (explain-away -0.003
  to -0.119 by direction, cosine NMS -0.016, WordNet siblings -0.038), since
  related nouns are present together (0.78 of the head's lookalike pairs
  against 0.34 of any two). No decoder on top of the head: (c) is a better
  fit of the head itself. `noun_chain.within` is the list ruler.
  **2026-10-13, § 14iq: (c) is closed.** The head refit to convergence is
  +0.0001 [-0.0068, +0.0074] on the same noun across images, a fifth of the
  +0.033 a qwen3-vl P(yes) label is worth, and +0.013 within an image (the
  jointly-fit bias). On this entry's own 1,245 chips no arm beats the stored
  head beside the judge (-0.002 to -0.027 in the cut's AUC; absent among kept
  0.144-0.165 against 0.138): the P(yes) head is redundant with the judge
  that taught it. The stored head stays in the cut.
  **2026-10-18, § 14jj: (a) is read** on 1,845 chips (138 images). On cards
  the cut never saw, the merge + image filter holds (0.148 -> 0.091, -0.057
  [-0.086, -0.030], 0.92 of present nouns kept). The stored qwen3-vl filter
  mostly does not: -0.014 [-0.056, +0.012], against -0.070 on the cards it
  was fit on, so § 14hy's 0.121 was mostly the cut fitting itself. A
  combiner fitted on the chips does not move the cut (-0.008 to -0.013, no
  interval excludes 0).
  **Left:** the filter is a stage only for merge-style captions, and none
  is written now. For stored qwen3-vl (~0.14-0.18 absent per noun) it is
  step 4 or the rate as it is - the owner's call. 727 dealt chips are
  unanswered, and finishing them tightens the stored held-out bound (59
  cards).
  **2026-10-22, § 14jy: Opus is not the slow teacher step 4 needs.** On 363
  owner chips of stored qwen3-vl nouns it is +0.028 [-0.017, +0.074]
  accuracy over the judge at a matched absent rate (38 against 33 of 65
  absent caught), at ~100k tokens per 100 images. Stopped at 400 rows
  (`nouns:checked`, `claude:opus-5.5`).
* **Code ready** — partial: `probes/caption_invented.py` (the judge's
  reading, cached per (image, noun)); the chip card and its tally
  (`probes/content_chips.py`, `/label?q=content`); the four judges' answers
  on the old chips (`probes/noun_judges.py`). `probes/noun_refit.py` (the head's refits, § 14iq). `deal` / `owner` /
  `filt` / `held` / `combine` / `cut` there and
  `caption_grounded.py`'s arms and `filter`. Not written: the filter as a
  stage, anything past nouns (colour, count, relation).
* **Time** — the deal ~1h, no card; the owner ~1,500 chips, under an hour at
  their pace; the filter and its tally ~2h; a prompt arm ~10 min of card per
  1,000 rows; the teacher is days of card and waits on 1-3.
