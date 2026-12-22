# 9. `align` — does the caption describe the image at all?


The ensemble's failure is not disagreement, it is confident invention: a giant
red eye captioned "a red flower", a 24x24 candle flame captioned "a white hand
with a yellow star". Comparing the captioners' text to each other cannot catch
either — most of the corpus has one describer beside the tagger, and on the candle the
two that existed were wrong together. The only referee is the image.

Pending is **per source, not per image**. The stage used to ask "does this
image have any `align` row", which made it one-shot: it scored whatever existed
the moment it first ran and never came back. `wd-tagger` was added after it and
went unscored on 5,962 images, and `artist` — written by `attrs.focus`, three
stages *later* — had 15 rows in the whole table against 21,175 images that have
`artist_text`. The one source `attrs` trusts above every model was structurally
the one source this stage could never see. Pending is now the stamp `aligned_at IS NULL` (`align.UNSCORED`), and every
writer of a source (`caption.run`, `attrs.focus`, `neighbors.run`, a re-clean)
clears it in the same statement.

So each source's subject phrase is scored against the image itself:
`cos(emb_image, siglip2_text_tower(phrase))`. One dot product against a vector
`embed-image` already stored, plus one 64-token text forward per distinct
phrase — the same shape and the same cost as `notpix`. 248 images/s, ~47
minutes corpus-wide.

Measured against a hand-written correct subject on the four images that
prompted the stage, the wrong subject scores lower by 0.063 (the candle), 0.136
(the eye) and 0.093 (a caterpillar concept sheet). It does **not** separate
"standing upright" from "on all fours": SigLIP2 grounds subjects, not poses.
That is the right trade — a wrong subject poisons a generator's conditioning,
a wrong pose is noise in one caption.

Independently confirmed since, against what a human said about the same image
(its `dataset` caption, or an `artist_text` above the gate): content-word
overlap rises 0.008 → 0.019 → 0.116 → 0.224 across the cos bands below 0.068,
0.068-0.10, 0.10-0.15 and above, against a null of 0.008. Monotone over four
bands, and `GATE` sits where the curve leaves the floor. The same measurement
found the tagger's comma list clearing the gate on 44% of images it is wrong
about, which is the "rank images, never sources" rule biting: a list fills the
text tower the way a long sentence does.

Like `notpix` it is a ranking, not a verdict. It decides which rows are worth
an expensive model, and nothing else.

Only the first sentence of a caption is scored: every captioner here names the
subject first (`caption.PROMPT` asks it to) and then spends three sentences on
colour and composition, which at 64 tokens would push the subject out
entirely. The tagger is exempt — it has no sentences and its whole list is
subject. An image with nothing scoreable still gets a row (`source = 'none'`,
`cos` NULL), because a row that can never be scored must still leave the
pending set.
