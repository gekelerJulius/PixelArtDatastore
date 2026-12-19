# § 14gx. A recolour can borrow its rep's merged caption with the colour words rewritten: pick-rate 0.134 -> 0.595 (+0.461 [+0.408, +0.511]), against 0.814 for its own merge (2026-10-04)

Entry 17, by the owner's route rather than entry 14's labels. A recolour
member gets no `attrs` call, so it has no `merged` caption, and its rep's
cannot be inherited: the colour words are the one thing a recolour changes.
The proposal (owner, 2026-10-04): take the rep's merged caption and have a
cheap text call change only the colour words, told what changed.

**What changed is exact, not estimated.** A proved recolour carries every pixel
of the rep to one colour of the member (`variants.relation`), so per rep
colour the member colour at the same pixels, and its share of the rep's opaque
pixels, is a lookup. Both sides are named off the XKCD colour survey,
restricted to 32 basic terms captions use (`probes/recolour_caption.py BASIC`;
the full survey calls a slate-grey shift "lichen" and "dusk"), nearest in Lab.
Changes under 2% of the drawing, and pairs whose two colours get one name, are
dropped. qwen3-vl rewrites the rep's caption, text only, with the list.

**Sample:** live non-rep members of a `variant` family where the member *and*
its rep hold a `merged` caption, 521; 485 re-prove as recolours and 484 have
both vectors, in 435 families. 43 have no colour-name change and keep the rep's
caption verbatim.

**Scorers.** `pick`: SigLIP2 cos(caption, member) > cos(caption, rep) on the
stored `emb_image` vectors - does the caption say which of the two images it
is. `f1`: colour words against the member's own merge. Paired bootstrap over
families, 5,000 draws.

```
                                   all (484)                 colour name changed (441)
pick  rep caption as is            0.134 [0.103, 0.167]      0.129 [0.097, 0.162]
pick  rewritten                    0.595 [0.545, 0.641]      0.635 [0.583, 0.682]
pick  member's own merge           0.814 [0.779, 0.849]      0.830 [0.794, 0.866]
pick  rewritten - as is           +0.461 [+0.408, +0.511]   +0.506 [+0.450, +0.557]
pick  rewritten - own merge       -0.219 [-0.274, -0.166]   -0.195 [-0.253, -0.141]
f1    rewritten - as is           -0.049 [-0.075, -0.024]   -0.053 [-0.082, -0.027]
```

Readings:

* **The rewrite closes 68% of the gap** between the rep's caption (0.134,
  which describes the *other* image 87% of the time) and a merge of the member
  itself (0.814). The member's own merge is the ceiling for the wrong reason
  too: it is a second qwen3-vl call that rewords everything (a lance for a
  sword, different items in an inventory grid), so part of the 0.219 is
  content drift that SigLIP happens to read as the member.
* **`f1` falls and is the weaker scorer.** It is scored against that same
  reworded caption, and the rewrite says the survey's word ("magenta",
  "maroon", "navy blue") where a captioner looking at the image says "pink and
  grey". Read by eye, the rewrites change the right words and only those
  ("teal wings and a purple dress" -> "grey wings and a navy blue dress"). The
  errors are naming errors: a nearest basic name is not always what a person
  calls a sprite's colour.
* **Cost.** 485 text calls in 121s, 241/min, with the card to itself; § 14g's
  vision `attrs` is 62/min. 166,253 live recolour members would be 11.5h of
  card, but only 8,769 of them have a rep with a merged caption today (36 min)
  - the rest wait on the rep's own merge.

Nothing deployed moves: no caption is written. Booking it as a stage is entry
17's open question.
