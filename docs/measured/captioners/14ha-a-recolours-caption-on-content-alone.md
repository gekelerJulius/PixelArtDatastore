# § 14ha. A recolour's caption on content alone: B and the filtered rep caption are one arm, the colour-free prompt leaks and loses, and A's lead is symmetric - each merge fits the image it was written beside (2026-10-04)

Entry 17's content ruler, the half § 14gx could not score: its pick-rate
asks "which of the two recolours", and option C's text is identical for both
by construction. Same sample as § 14gx (`probes/recolour_caption.json`,
485 members in 436 families).

**The ruler.** R@1 of the member among its K=20 nearest live images that are
not its relatives (no shared group, no dupe edge, cos < 0.98; chance 0.048),
with every arm's colour words stripped by one filter, so the arms compete on
content alone. Two text towers over the stored `emb_image` vectors: SigLIP2's
and `pixel_nouns`' (what `pad search` reads, § 14gh). Paired bootstrap over
families, 5,000 draws. `strict` also strips value words (dark, light, bright,
pale, ...) and -ish / -coloured compounds; every reading below holds under it.
`probes/recolour_caption.py colourfree`, then `content [strict]`.

**Arms.** A: the member's own merge. B: the rep's merge with its colour words
rewritten (§ 14gx). C filter: the rep's merge as it is. C prompt: the rep
re-merged by `attrs.build_prompt` with one added sentence, "never name a colour
or a shade" (436 calls in 177s, 146/min, card 96% at 186W).

```
R@1, colour words stripped          siglip2                    pixel_nouns
A own merge                         0.223 [0.187, 0.262]       0.313 [0.271, 0.357]
B rewritten                         0.200 [0.165, 0.239]       0.243 [0.205, 0.283]
C filter (rep merge)                0.202 [0.167, 0.242]       0.243 [0.205, 0.285]
C prompt (colour-free merge)        0.151 [0.120, 0.185]       0.227 [0.189, 0.267]
floor: another family's caption     0.035 [0.020, 0.052]       0.037 [0.021, 0.054]
C filter - A                       -0.021 [-0.059, +0.019]    -0.070 [-0.113, -0.028]
C prompt - C filter                -0.052 [-0.084, -0.019]    -0.016 [-0.057, +0.023]
mirror: R@1 of the *rep* among its own neighbours
  member merge                      0.186 [0.152, 0.223]       0.237 [0.197, 0.279]
  rep merge                         0.212 [0.174, 0.254]       0.328 [0.277, 0.381]
  rep merge - member merge         +0.027 [-0.012, +0.064]    +0.091 [+0.049, +0.131]
strict filter: C filter - A        -0.016 [-0.057, +0.025]    -0.064 [-0.108, -0.023]
               mirror              +0.010 [-0.029, +0.048]    +0.070 [+0.028, +0.111]
```

Readings:

* **B and C filter are one arm on content** (0.243 against 0.243). The rewrite
  touches only colour words, so once those are stripped nothing is left to
  tell them apart. B's whole value is its colour words, and those are exactly
  what C hands to the palette.
* **The prompt route for C is dominated by the filter route.** It still names
  a colour in 77.7% of captions (the rep's merge: 98.6%), because the facts
  block lists the dominant colours. It also loses content: -0.052
  [-0.084, -0.019] on SigLIP2, and on `pixel_nouns` a tie within ±0.06. A
  filter cannot leak, and it costs nothing it was not told to take.
* **A's lead is not content that the member has and a shared caption lacks.**
  On `pixel_nouns`, the member's own merge beats the rep's on the member by
  0.070. Asked of the rep, the sign flips: the rep's merge leads by 0.091.
  Both are the same drawing, and the gap is the same size in both directions,
  so it measures the fit of a caption to the image vector it was written
  beside (sources that looked at that file, words that colour-correlate with
  its vector, such as "fire" or "night"). It is not a content error in the
  shared caption. On SigLIP2, both gaps are inside ±0.06.
* **What the 0.07 does cost.** Text retrieval of one specific member, by a
  64-token tower, against non-family look-alikes. It is about a third of
  `pixel_nouns`' R@1 here. Whether that matters is the owner's reading. A
  generator conditioned on content text plus a palette does not read it.

Nothing deployed moves, and no caption is written. Entry 17 is left at the
owner's pick, now with both rulers read.
