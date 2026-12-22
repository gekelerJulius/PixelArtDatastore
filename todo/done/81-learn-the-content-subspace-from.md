# 81. Learn the content subspace from content labels, not by subtraction

* **Status quo** - "content" is currently defined negatively: `V` minus the
  colour axes (§ 14ed, label-free from recolour families) minus the medium
  axes (§ 14ec, a fitted head). That is a complement, not a definition, and it
  has two known weaknesses, and § 14ee is the first one measured: projecting
  colour out of the `neighbours` ranking moved its material **+0.005
  [-0.027,+0.037]** on a 0.464 base - flat, where recolour retrieval moved
  +0.2796 for the identical projection. Removing one named nuisance from a
  space that is mostly *unnamed* nuisance changes nothing about subject.
  64 colour axes carry **0.526** of a unit vector's
  energy, so the remainder is a large subtraction whose rank is chosen by taste;
  and nothing checks that what is left is *subject* rather than everything else
  that is not palette (composition, sheet layout, resolution, artist habit).
* **Improvement** - fit the content subspace *positively*, from labels, and use
  the subtractive one as the control rather than the answer. Three sources, and
  the split between them is the point:
  * **fit, free, 7M rows** - the captions the corpus already has, reduced to
    their content part. Strip the medium/style vocabulary (it is enumerable:
    `medium.py`'s prompts and the `image_facets` style/medium values are the
    stoplist) from `merged`, embed the remaining noun phrase with the SigLIP2
    *text* tower that `align` already runs, and fit a ridge map
    `W: emb_image -> that text vector` in closed form. The row space of `W` is
    a content subspace defined by what artists and captioners actually said the
    picture is of, with no annotation and no card.
  * **eval, not fit** - TheKnownWorld's 154 game sprites in 8 content classes,
    already a first-class eval source (`bench.evalset(db, n, source=<dir>)`),
    and the 777 hand-written subjects. Both are far too small to fit 1152
    dimensions and exactly the right size to score one.
  * **the agreement test** - principal angles between the ridge row space and
    the complement of the colour+medium subspaces. If the two constructions
    agree, the cheap one is licensed everywhere; if they do not, the angle names
    what subtraction was throwing away, which is the more interesting outcome.
* **Yardstick** - KnownWorld class cat@1 and the § 14ee neighbour material
  (`probes/content_neighbours.py`, which runs unchanged against any projection)
  must *rise* - the second is the one the subtractive version already failed,
  so it is the discriminating test and not a formality - while the medium head (§ 14ec) and recolour retrieval behave
  the
  way § 14ed's projection makes them - all at matched rank against both the
  subtractive projection and a random orthonormal control, paired over items.
* **Code ready** - **partial**. The text tower, the eval sets, the heads, the
  projection and the bootstrap all exist; the caption-stripping and the ridge
  fit do not, and neither does a loader that streams 7M (vector, text) pairs.
* **Time** - a day of human work; CPU only, and the text side is cacheable the
  way `finetune.TEXTCACHE` already is.

**2026-09-21 — it is not a caption-discrimination basis.** The 256-axis ridge
basis was tried as the content half of a caption picker: keeping only its span
on both the image and the text side gives chance at every rank, +0.011
[-0.054,+0.072] at 256 axes against a +0.196 full-vector effect on the same
images (`docs/measured/captioners.md` § 14eh). Expected, in hindsight - it is
fit to *predict caption text from an image vector*, which is a different
objective from separating a right caption from a wrong one - but it means this
entry's worth rests entirely on the cat@1 eval it was built for, and not on
downstream reuse.

**2026-09-27 — raised, and it now has two consumers.** The owner's goal for the
generator is content from a description, style from reference images or author
names, and mood and perspective beside them, each as clean a part of the
embedding as it can be made. This entry's content map is what entry 103's style
subspace projects out, and its noun extraction and stoplist are shared with
entry 101's content tagger. Weight each caption row by its agreement (across
captioners, the author's title, and the image cosine) rather than filtering on
it, and read entry 102 before trusting the image cosine as one of the terms.

**2026-09-28 — ruled out (§ 14fd).** Fitted on 269,832 live stripped `merged`
captions (colour words stripped too), unweighted and captioner-agreement
weighted, read as W's row space, reduced-rank, and PLS loadings. None rises:
KnownWorld cat@1 bounded at ≤ +0.067 and the neighbour material at ≤ +0.055,
both tying a random span of the same rank. The ridge's row space is clean of
colour and medium but holds no more subject than random; its loadings are the
image's own principal axes. The fit is 0.16 cos above a shuffled floor and
flat past 80k rows, so 7M rows would not change it.
