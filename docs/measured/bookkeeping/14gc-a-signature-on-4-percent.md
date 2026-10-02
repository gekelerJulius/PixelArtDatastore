## 14gc. A readable signature is on 4% of unknown-author images, and no uploader's handle on 300 named ones

`probes/author_sig.py`, entry 109 part 7, 2026-10-02. The owner's bars: a
confirmation pass ("is the uploader's name written in the image") on named
rows, and an open reading pass over unknown rows only if >= 10% of 300
hand-read unknown-author images carry a readable signature.

`qwen3-vl` was asked for any signature, username, watermark or credit on 300
live images with no resolved author (freepixel, pxart, searx, knownworld,
pixeljoint, OpenGameArt) and 300 with a scraped person. 9.6 and 7.8 img/s,
pipeline stopped.

| | of 300 | 95% interval |
|---|---|---|
| unknown: the model read some text | 16, 0.053 | [0.031, 0.085] |
| unknown: a readable signature, by hand | 12, **0.040** | [0.021, 0.069] |
| named: the model read some text | 16, 0.053 | [0.031, 0.085] |
| named: the text contains the uploader's handle | 0, **0.000** | [0.000, 0.012] |

**Unknown rows.** Of the model's positives, 12 are signatures (`bp`, `VKA`,
`gunpeg`, `LPX`, `Juan J. Martinez`, ...) and the rest are the subject's name,
a publisher's logo or a book cover's author. The probe is not blind: 124 of
the 284 negatives were read by hand on contact sheets (`sheet`) and none has a
readable signature - 0 of 124, upper bound 0.029 - with one mark too small to
read. Twelve found plus at most 0.029 x 284 missed is **6.8% at the outside**,
two thirds of the 10% bar, so the open reading pass is not booked. The sheets
show each image at 384 px, so a signature smaller than that resolves is in
neither count; it would not be "readable" to the model either.

Even the 12 would not resolve to anybody: most are initials.

**Named rows.** No uploader's handle is written in any of 300 images, upper
bound 1.2%. A confirmation pass over 6.1M named rows at 7.8 img/s is **9 days
of card** to confirm at most 1.2% of them, and is not booked.
