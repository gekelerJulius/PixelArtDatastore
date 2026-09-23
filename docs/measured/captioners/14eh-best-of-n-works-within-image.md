# § 14eh. Best-of-n works *within* an image (+0.196), and the colour half of the story was a variance artefact (2026-09-21)

§ 14eg killed the cosine as a bad-caption gate at AUC 0.378. That was the
across-image question - is a right caption's cosine higher than a wrong one's,
on *different* images - and it is the wrong one for best-of-n, which never
compares two images. It compares n candidates for the same image and keeps one,
so a monotone per-image offset (a vague caption sits high against any sprite)
destroys the AUC and is harmless to the picker.

`probes/caption_rerank.py`, 173 images of the 800-row `opus` draw that carry at
least one right and one wrong candidate, 1008 candidates (5.8 each, 0.500 of
them right), stored corpus captions against SigLIP2's own text tower. The base
is picking uniformly among that image's candidates, which is what `caption`
does today by taking the first sample. `gt-opus`/`gt-human` are excluded - they
are the label (§ 14u) - and `merged` is excluded in a second arm, since it is
derived from the other candidates.

```
argmax cos, all candidates   picks right 0.694  vs 0.498  (+0.196 [+0.138,+0.254])
  picked: merged 82, qwen3-vl 34, florence2 32, joycaption 14, eagle2.5 8, qwen3.8-27b 3
158 images, no merged        picks right 0.684  vs 0.472  (+0.211 [+0.149,+0.274])
```

So the reranker exists, it costs a lookup rather than a model (`align.cos` is
already stored per `(image_id, source)`), and it is not one verbose model
winning: six sources are picked. This is what `attrs.build_prompt` now orders on.

## The colour claim, and why it was wrong

Dropping colour axes (§ 14ed) from the image side degrades the picker, and the
first read of that was "SigLIP2's right-vs-wrong discrimination here is carried
by colour". **It is not.** A random orthonormal subspace is the wrong control:
512 of 1152 random directions take 44% of the energy uniformly, which a cosine
ranking barely feels, while the colour axes are top-variance directions and take
far more. The matched control is the leading PCA directions of `emb_image` -
as label-free as the colour axes, and carrying comparable variance:

```
              colour          PCA             random orthonormal
minus  64    +0.120          +0.068          +0.219
minus 128    -0.024          -0.007          +0.201
minus 256    -0.088          -0.070          +0.190
minus 512    -0.099          -0.111          +0.184
```

Colour and PCA are within noise of each other at every rank and the random
control is flat throughout. What the colour arm measured is "remove enough
top-variance energy and a cosine stops ranking", and colour axes are simply
top-variance. Nothing here says colour carries the caption signal, and the
earlier arm must not be cited for it.

## Content and colour are not separable inside `emb_image`

The follow-on question was the useful one: weight the score so a wrong subject
costs more than a palette disagreement. Entry 81's ridge basis is content that
is not colour by construction (0.095 of its energy in the 64 colour axes,
principal angles median 53.6°), so the arm is keeping only its span on both
sides - both towers share the space, so the text side projects identically.

```
content  16 axes   0.509  (+0.011 [-0.060,+0.080])
content  64 axes   0.462  (-0.036 [-0.095,+0.027])
content 128 axes   0.445  (-0.053 [-0.118,+0.014])
content 256 axes   0.509  (+0.011 [-0.054,+0.072])
```

Chance at every rank, and with a bound: the interval tops out at +0.080, so a
content-only score retains **at most 41% of the full vector's +0.196** and the
point estimate is zero. The probe is not blind - the same images and the same
code resolved the +0.219-vs-+0.184 control differences. Taken with the section
above: the signal is not in the colour subspace, not in the content subspace,
and dies when any comparable slice of top variance is removed. It is spread
across the bulk, and `emb_image` cannot be split into the two halves the
weighting would need.

## Where the two *are* separable: the text

Content and colour separate by vocabulary, not by geometry, and the score for
that already exists. `bench.agreement` counts how many of an image's other
candidates share a content word with this one; `bench.FILLER` holds every
colour name, so a palette disagreement is free and a wrong subject is not. It
uses no label and no model at all:

```
agreement                 picks right 0.578  vs 0.498  (+0.080 [+0.027,+0.138])
  picked: eagle2.5 55, merged 38, joycaption 37, florence2 28, wd-tagger 7, qwen3-vl 5
agreement, no merged      picks right 0.576  vs 0.472  (+0.103 [+0.044,+0.165])
agreement + cos tiebreak  picks right 0.671  vs 0.498  (+0.173 [+0.118,+0.228])
```

Real and non-zero - the free, colour-blind, content-only picker is worth +0.080
- but 0.41 of the cosine's effect, and combining the two is **worse** than the
cosine alone (+0.173 vs +0.196). It also picks a completely different set of
sources, eagle2.5 first where the cosine takes `merged` first, which is what
§ 2e's independence argument predicts and why the naive sum loses. A content
priority is therefore buildable, and today it costs accuracy to prefer it.
