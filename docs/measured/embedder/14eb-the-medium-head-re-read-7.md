# § 14eb. The medium head re-read on 7,623 answers: accurate, and labelled where the corpus no longer is (2026-09-20)


`pad medium --fit`, before arming the gate to retire (TODO 76). 7,623 answers,
2,021 of them not pixel art - up from the 6,663 of § 4f.

**P(pixel art): AUC 0.9846** under family folds, and held out by whole source it
beats the zero-shot notpix score everywhere it can be read:

| source held out | n | not pixel art | head | zero-shot |
|---|---|---|---|---|
| hf:opengameart | 846 | 113 | 0.9782 | 0.9770 |
| reddit:PixelArt | 2,453 | 225 | 0.9611 | 0.9211 |
| itch | 72 | 25 | 0.9191 | 0.8000 |
| reddit:IndieDev | 1,105 | 892 | 0.9026 | 0.8240 |
| reddit:gamedevscreens | 533 | 435 | 0.8935 | 0.8417 |

The kind head is the weak half, unchanged in shape: balanced accuracy 0.713 over
seven kinds, carried by 3d render 403/479 and UI/text 298/351 against screenshot
52/112, vector 37/61 and digital painting 86/152 (TODO 13's cards).

**What the table cannot show is the point.** Every source in it is a source that
had 20 labelled images on each side. The corpus is now 55% `spriters` (4.42M
live, **210 labels**) and 26% `pixilart` (2.10M live, **none**) - 81% of the
corpus, and neither is in the held-out report at all. So "AUC 0.9846" is read on
the reddit/OGA corpus this project started as, not on the one it is. The gate
deck fixes the larger half for free rather than by a new deck: it draws
uniformly over what the gate holds back, and 17,012 of those 36,471 rows are
`spriters`. This is § 14af's rule arriving from the other side - split by source
before quoting a number, and notice when a source has no rows to split.
