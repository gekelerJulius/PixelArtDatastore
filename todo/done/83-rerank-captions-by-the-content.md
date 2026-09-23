## 83. Rerank sampled captions by the content-only image-text cosine — done

**Result: the rerank works, but the "content-only" half of the idea does not.**
Written up as `docs/measured/captioners.md` § 14eh; probe is
`probes/caption_rerank.py`.

* The premise was wrong in a way worth keeping. This entry read § 14eg's AUC
  0.378 as "the whole reranking idea is dead". That AUC is the *across-image*
  question and best-of-n never asks it: within an image, argmax cosine picks
  the right caption **0.694 of the time against a 0.498 random-choice base,
  +0.196 [+0.138,+0.254]** over 173 images, +0.211 with `merged` excluded. A
  yardstick can be measured on the wrong question and still come out clean.
* The colour projection this entry proposed degrades the picker, but so do the
  leading PCA directions of `emb_image` at every matched rank, and random
  orthonormal directions of the same rank do not. The colour arm measured
  variance removal, not colour.
* Content and colour do not separate inside `emb_image`: keeping only entry
  81's content basis on both sides is chance at every rank, +0.011
  [-0.054,+0.072] at 256 axes - at most 41% of the full effect, point estimate
  zero. That closes the "weight content above colour" idea *on this vector*.
* `bench.agreement` is the same idea on the text, where the vocabularies do
  separate: +0.080 [+0.027,+0.138] free and colour-blind, and it costs accuracy
  to prefer it over the cosine (+0.173 combined vs +0.196 cosine alone).
* Shipped: `attrs.build_prompt` orders the model descriptions by this image's
  stored `align.cos`, falling back to the static per-size `rank(drawn)` where
  `align` has no score. `tests/test_attrs_order.py` pins both branches. No new
  compute - `align` already stores the cosine per `(image_id, source)`.

**Not spent**: the sampling arm (n samples of *one* captioner, subj@12 against
n=1) was never run. The picker measured here routes between *models*, which is
what the corpus already holds; a same-model best-of-n is a separate question and
costs card.
