## 17. How does a recolour get its caption? (open)

* **Status quo** — a non-representative member gets no `attrs` call; it keeps
  its own `florence2`/`wd-tagger` captions and exact palette, and no `merged`
  caption (5 corpus-wide, § 13d). The rep's caption cannot simply be shared:
  it reads as the other image 87% of the time (§ 14gx).
* **Improvement** — pick one of the three ways below. Yardstick: content
  first, colour second, and they need different rulers (see "the ruler").
* **Code ready** — partial: option B is `probes/recolour_caption.py`; A is the
  existing stages pointed at members; C is a prompt line or a word filter.
* **Time** — A ≥44.7h of card (`attrs` alone at 62/min over 166,253 members);
  B 11.5h (36 min today, 8,769 members with a merged rep); C ~0 per member.
  Open question, the owner's.

**The options:**

* **A. Every member gets its own caption.** The quality bar: SigLIP2 picks the
  member over its rep with its own merge 0.814 of the time. Costs a full
  per-image caption for what is one drawing.
* **B. Rewrite the rep's colour words off the exact colour map** (§ 14gx,
  2026-10-04). Measured: pick-rate 0.134 -> 0.595, +0.461 [+0.408, +0.511],
  68% of the way to A. The owner's read: good, but too far behind A to take
  as it stands. The misses are colour naming, so a better vocabulary is the
  lever if B is kept.
* **C. One colour-free caption per family, shared by every member.** The merge
  is told not to name colours, or a fixed colour-word set is filtered out
  afterwards; colour then comes only from the palette, which the generator
  already conditions on as its own part. Cheapest, and consistent with that
  design. The risks this entry's older header named: a subject defined by its
  colour ("a red slime") loses a word that was content, and with the prompt
  route a leaked colour word is now wrong on every recolour - the filter
  route cannot leak, but strips colour-named subjects too. Open: colour-free
  for families only, or for the whole corpus so that text never carries
  colour.

**The ruler.** § 14gx's pick-rate (member vs its rep) is a colour ruler; it
cannot score C, whose text is identical for both by construction. So the
comparison is: content - R@1 of the member among non-family neighbours, with
every arm's colour words stripped by the same filter, so A, B and C compete
on content alone; colour - B against A's colour words on the pick-rate, and
C's colour is the palette's, so it is exact by definition. A few hundred
members on `qwen3-vl` is the sample; nothing corpus-wide before it.
