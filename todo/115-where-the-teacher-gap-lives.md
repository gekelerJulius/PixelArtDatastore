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
