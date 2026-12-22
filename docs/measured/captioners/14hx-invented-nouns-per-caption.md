# § 14hx. Invented nouns per caption, read by a judge: today's merge carries 1.17 nouns the image does not show, qwen3-vl 0.16 (2026-10-10)

The owner, labelling § 14hv's deck: the long caption is often partly made up,
and invented content should count against a caption. This is a first automatic
reading of that, `probes/caption_invented.py`, on § 14hu's arms and rows
(1,000 `--set corpus` rows; 223 of them gated scene rows).

Every content noun of a caption (`content_chips.nouns`) is one claim. § 14fr's
judge is asked each with the image - "Does it contain <noun>? Answer yes or
no." to qwen3-vl, P(yes) off the first token, cut at 0.5. 8,904 requests at
41.7 req/s; the card was not read (the probe printed before `bench.card`
filled its dict, since fixed), so that rate has no utilisation beside it.

| caption | median words | nouns | nouns judged absent [95%] | absent nouns per caption | captions with at least one [95%] |
|---|---|---|---|---|---|
| qwen3-vl alone | 18 | 2.1 | 0.077 [0.065, 0.089] | 0.16 | 0.135 [0.114, 0.158] |
| merge, qwen3-vl + artist's words | 29 | 2.4 | 0.120 [0.106, 0.134] | 0.29 | 0.229 [0.203, 0.256] |
| merge, all sources | 47 | 5.5 | 0.125 [0.115, 0.135] | 0.69 | 0.459 [0.428, 0.490] |
| **merge, no qwen3-vl (what `attrs` writes for the backlog)** | 49 | 6.5 | 0.181 [0.170, 0.191] | **1.17** | **0.640 [0.609, 0.670]** |

Gated scene rows only (223): 0.21, 0.38, 0.79 and 1.35 absent nouns per
caption, and 0.170 [0.123, 0.226] against 0.682 [0.616, 0.742] of captions
with at least one. Intervals on the noun share are 1,000 bootstraps of images.

## What the number is and is not

* **The order is the result, the levels are not.** Against the owner's chips
  this judge calls 0.090 of the *present* nouns absent and catches 0.777 of
  the absent ones (§ 14fr). qwen3-vl's 0.077 is under that false-alarm rate,
  so its true rate is not told from zero here; corrected with those two rates
  the four arms read 0.000, 0.043, 0.050 and 0.132 of nouns. The chips those
  rates come from were dealt from another population, so the correction is a
  guide, not a figure.
* **One arm is judged by its own author.** A model that wrote "river" tends to
  answer yes to "river", so qwen3-vl's rate is a lower bound. The merge arms
  are not affected the same way: their extra nouns come from florence2,
  wd-tagger and the artist's words. Only a person's answers on the same
  (image, noun) chips fix this, and the chip card already exists
  (`/label?q=content`).
* **Nouns only.** A wrong colour, count, action or relation ("to the left
  of") is not a noun and is not counted. The owner's observation covers
  those too.
* **A merge adds invention to the caption it is handed**: +0.13 absent nouns
  per caption on top of qwen3-vl with only the artist's words beside it, and
  the artist's words are where they come from ("for my friend's game" names
  things the image does not show).

Entry 140 carries what follows: the owner's chips on caption nouns as the
non-circular truth, then the ways to lower the rate.
