# § 5. How to measure this stuff


Rules that cost a wrong conclusion each.

**Draw negatives from the same kind.** Scoring a style tag against a random
*object* tag measures genericness, not style: stock SigLIP2 "scores" 0.9647 on
style tags whose whole vocabulary is `pixel art`, `pixel art sprite`,
`24x24 pixel art sprite`. Same-kind negatives put both models near chance.

**Negatives must come from the same pipe as the positives.** Scoring `notpix`
against the clean dataset slices returns AUC 1.0000 — and so does
`pixel_scale` + `n_colors` with no embedding at all, because those are pristine
16x16 PNGs and the negatives are large reddit JPEGs. That measures the ingest
path. Rescored against `reddit:PixelArt`, the same prompt list scores 0.92–0.95
and the number means something (§ 4e).

**Hold out the axis you will generalise over, not a random fold.** A logistic
probe over `emb_image` beat the zero-shot prompt list on every 5-fold split and
lost on half the classes when the whole class was held out (§ 4e). Each
negative class was one subreddit, so a random fold let it learn the subreddit.
The question was never "another image from these three sources"; it is "the
next contaminant nobody scraped".

**A label set assembled by keyword is not a label set.** § 4d's screenshot-vs-
sprite AUC took the 40 `gt-opus` subjects matching photo/screenshot/render/ui
words as negatives; they read `gameboy screenshot`, `tileset screenshot`,
`character preview ui` — all pixel art. Read the labels, all of them if there
are only 40. The tower-vs-tower comparison survived; the absolute number did
not.

**Band tags by document frequency (0.5–20%).** `general` is on 2,140 of 2,142
held-out images and `solo` on 2,111 — a negative drawn from the head is usually
true of the image too.

**Cluster-bootstrap by image.** An image's twelve tags are not twelve
independent trials, and the entire read of run 1 turned on whether a delta's CI
crossed zero.

**Label noise attenuates, it does not flip.** Two evals of the same quantity
gave −0.018 and −0.070; the direction was the finding, the magnitude was the
label quality. Prefer the clean small set for size, the noisy large one for
direction, and never quote one alone.

**pixelgpt's GT is a generation prompt, not a description.** `meta` carries
`caption_normalized` plus a taxonomy family/category, so a mismatch may be the
generator failing to render the prompt: `7569` is `"juice box home"`, family
`05_food_and_drink`, and reads as a carrot to two independent captioners.
knownworld's 144 known-subject sprites are the cleaner anchor.

**Composite transparency onto mid-grey, never white.** Four of 20 knownworld
sprites are pure white on alpha; composited onto white they are invisible, and
three models independently reported "blank image". Check anywhere the pipeline
flattens alpha.

**`bench.embedders` embeds its own images**, so `pad bench embed` and a
held-out AUC cost minutes and need no `emb_*` table. The corpus-wide `pad embed
<model>` pass (~5h) is only worth paying once a verdict is good.
