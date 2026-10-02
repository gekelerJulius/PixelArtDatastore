## 115. Where does the 0.035 between the noun head and qwen3-vl live?

* **Status quo** - on the chip deck the student (a head over `emb_image`)
  scores 0.854 and the teacher (qwen3-vl's P(yes)) 0.889. Every lever on the
  student has come in flat, inside an upper bound under half the gap: more
  rows, bigger heads, removing the style axes, an image-tower LoRA, a
  text-tower LoRA (entry 101's reads, § 14fv, § 14gf). The head adds nothing
  on top of the teacher (0.891 against 0.889), so it copies the teacher's
  mistakes. Nothing says which ceiling binds: the information in the vector,
  the teacher's errors, or the owner's own consistency, which caps what the
  deck can read and has never been measured on chips.
* **Improvement** - a split of the gap that says which lever is next.
  **Yardstick:** two numbers.
  1. **Disagreements (CPU, data on file).** For every deck chip with an
     image-first answer, take the teacher's P(yes) and the MLP head's score,
     each cut at the threshold that maximises its own accuracy on the deck.
     Tally the chips where they disagree by who the owner sided with, and
     the chips where both agree and are wrong. Bootstrap over images.
     * Teacher right on most disagreements: the vector is missing it, so
       94's content step is next.
     * Shared errors at least as many as the teacher-right disagreements:
       the label is the limit, so 108 is next, then a combiner over both
       prompt orders, caption mentions and wd fit on the owner's answers.
  2. **The owner against themselves.** Re-deal 50 answered cards blind.
     `verdicts` keeps every answer, so agreement and the pair AUC of answer 1
     against answer 2 come out of the table directly. If that AUC is under
     ~0.93, the 0.889 teacher is near the top of what this deck can show,
     and the content line stops.
* **Code ready** - mostly. `content_distill.verify` already loads the deck,
  the teacher's answers and the head; the tally is ~30 lines beside it. The
  re-deal needs `content_chips.draw` to take already-dealt ids, ~10 lines.
* **Time** - ~1h of code and seconds of CPU for part 1; 50 cards of the
  owner's time for part 2.

**2026-10-02, part 1 measured (§ 14gg).** Paired on the 189 cards the
teacher was asked about, the gap is +0.016 [-0.011, +0.044], not 0.035. The
teacher wins 56% of the pairs the two disagree on, an interval that includes
half. Shared chip errors equal the teacher's wins (ratio 1.00 [0.77, 1.31]).
So it is not the vector, and the owner's answers alone do not fix it either:
108's combiner is +0.004 without the teacher and +0.032 with it, which is
entry 116. **Part 2 is dealt**: 50 cards (400 chips) are at `/label?q=again`.
`probes/content_chips.py --self` reads them once they are answered.

**2026-10-02, part 2 measured and the entry closed (§ 14go).** 53 cards
(368 chips) came back answered twice. The owner agrees with themselves on
0.905 [0.870, 0.933] of chips, and the flips are symmetric (17 / 18). The
0.93 bar compared a yes/no ranker with a continuous teacher, so it was
redone like for like on the same chips. The owner's first answer beats the
teacher cut to a yes/no by +0.129 [+0.036, +0.240], and beats its P(yes) by
+0.051 [-0.061, +0.183]. Label noise does not cap the deck at 0.889, so the
content line does not stop on this read. Neither part names a lever that
reaches the remaining headroom. The vector (§ 14gg), the teacher at score
time (§ 14gi) and the blend (§ 14gl) are each spent.
