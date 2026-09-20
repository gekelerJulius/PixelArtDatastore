# § 14cf. The reject-like ranking on repaired vectors: 40 of its top 100 are byte-identical copies of a manual reject (2026-09-11)


TODO entry 35's re-run, which § 14be had deferred until the cleaner's damage
was out of the vectors. `pad reject-like` embedded the 501 `manual_review`
rejects on cores 8-19 with `PAD_DEVICE=cpu` and scored all 1,214,141 kept
vectors against them, with the pipeline up: **10.5 minutes** end to end
(13:46:56 -> 13:57:28). Each candidate row now names the reject it sits
closest to (`image_probes.value`), which is what the new deck shows beside it.

| top 5,000 by cosine to the nearest reject | |
|---|---|
| lowest cosine kept | 0.9770 |
| at or above 0.99 | 535 |
| at 1.0000 | 57 |

The head is not the blanks any more. § 14be's first run had `true_colors = 1`
rows as its top two dozen; in today's top 100, **7** have two colours or
fewer. What the head is instead:

| top 100 | |
|---|---|
| same `sha256` as the reject beside them | **40** |
| distinct rejects they sit next to | 39 |
| sources | `hf:opengameart`, `reddit:PixelArt`, `itch` |

**40 byte-identical copies of files a person rejected are still in the
corpus.** A manual reject retires one row; nothing here looked for the same
bytes under another path. Whether it should is a policy question - the
reject button is a judgement about an image, and these are the same image -
and is not answered here. The precision of the rest of the ranking is the
entry's yardstick and needs a person: `/label?q=rejectlike` walks it closest
first, records keep and reject alike, and prints the rejected fraction of the
top 25, 50 and 100 with exact intervals.
