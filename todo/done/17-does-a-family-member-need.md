## 17. How does a recolour get its caption? (done)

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

**2026-10-04, the content ruler read (§ 14ha).** R@1 among 20 non-family
neighbours, with colour words stripped, on § 14gx's 485 members:
* B and C filter are one arm (0.243 / 0.243 on `pixel_nouns`).
* C's prompt route still names a colour in 77.7% of captions and loses
  -0.052 [-0.084, -0.019] on SigLIP2, so C means the filter.
* A leads by 0.070, and the mirror flips it: the rep's merge leads on the rep
  by +0.091 [+0.049, +0.131]. So the lead is fit to the image a caption was
  written beside, not content a shared caption lacks.

The owner's pick on § 14ha: C by filter, families only.

**2026-10-04, closing A's lead for free (§ 14hb).** The member's *diff tags*
(its wd tags the rep's lack, with colour-naming tags dropped) prepended to the
filtered rep caption tie A: +0.072 [+0.033, +0.110] over C on `pixel_nouns`,
+0.002 [-0.041, +0.045] against A. The rep's diff tags in the same slot do
nothing (+0.002), so the gain is the member's own reading. wd-tagger already
runs on every image, so this costs no card and no stored row. A text-only
re-merge also reaches A on `pixel_nouns` (-0.012), but costs 14.2h and does
not help SigLIP2.

**2026-10-04, built.** `variants.captions(db, ids)` reads a family's text at
read time from the rep's one `merged` row and each member's own `wd-tagger`
row. Nothing is written per member. A recolour family reads `own tags the rep
lacks, minus colour ones. uncoloured(rep merge)`, the rep included (its diff
is empty), and a copy reads the rep's merge as it is. On § 14hb's 485 members
it is the scored 3s arm, word for word, on 483. The other two keep a leading
`. .` emoticon tag that the probe's `lstrip` ate. The image page in `pad
browse` shows it as "family text".

Not wired into a trainer. `finetune.content_rows` reads only an image's own
captions, and adding 166k members' text to a run is a decision for that run,
not for this entry. Stripping left gaps such as "armor with and tones" in 42%
of rep merges. § 14hc cuts a colour with its phrase instead: 3% broken, and
content within -0.010 [-0.032, +0.012] of the scored filter. § 14hd adds
20 hue words (a "blonde" was left in 10.8% of held-out merges) and the
predicate/participle residue; a spaCy parse was no better and lost more words.
v2 is what `pad browse` serves: member 2365380's family text reads "with
hair" where its rep's merge says "blonde hair".
