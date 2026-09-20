# § 14m. Entry 11's per-source breakdown: `emb_pixel` wins everywhere (2026-09-05)


Entry 11 asked for a per-source reading of entry 1's caption AUC before
`emb_pixel` replaces `emb_image` anywhere - the worry being that a fine-tune
whose pairs are 52% `reddit:PixelArt` titles helps least on the 38% of the
corpus that is `hf:opengameart`. It does not: the fine-tuned text tower wins on
**all 14 sources** of the hand-labelled set, and wins *largest* on the two
slices that contributed fewest pairs.

AUC is right-caption-versus-wrong-caption with the negatives drawn **within the
same source**, which is the harder question and the one a per-source table is
for. The image vectors are the stored `emb_image` ones for both arms, because
the image tower is frozen - so this ran on the E-cores while the card
captioned, and cost no GPU (CLAUDE.md, "A CPU bench does not need the card").

| source | n | siglip2 | pixel | delta |
|---|---|---|---|---|
| `hf:lpc-4view` | 40 | 0.5715 | 0.6769 | **+0.1054** |
| `hf:opengameart` | 35 | 0.7702 | 0.8248 | **+0.0546** |
| `itch` | 78 | 0.9155 | 0.9515 | +0.0360 |
| `reddit:PixelArtNSFW` | 55 | 0.8529 | 0.8875 | +0.0347 |
| `searx:things` | 56 | 0.7394 | 0.7729 | +0.0334 |
| `reddit:gamedevscreens` | 51 | 0.9153 | 0.9443 | +0.0290 |
| `reddit:IndieDev` | 78 | 0.9064 | 0.9334 | +0.0270 |
| `reddit:PixelArt` | 79 | 0.9218 | 0.9484 | +0.0266 |
| `searx:pixel art` | 53 | 0.9122 | 0.9347 | +0.0225 |
| `pxart` | 41 | 0.8476 | 0.8671 | +0.0195 |
| `reddit:AnimatedPixelArt` | 58 | 0.9059 | 0.9195 | +0.0136 |
| `pixelgpt` | 78 | 0.9732 | 0.9855 | +0.0123 |
| `freepixel` | 80 | 0.9497 | 0.9590 | +0.0093 |
| `sprites-5class` | 78 | 0.9430 | 0.9502 | +0.0072 |
| mean over sources | 860 | 0.8660 | 0.8968 | +0.0308 |

**The leakage question, asked before the table is used.** The fine-tune's pairs
are `dataset` captions and `artist_text`, and `HELD_OUT` excludes only
`knownworld` and pixelgpt's own test split - so 303 of these 860 images were
themselves training pairs, under a different caption than the one scored here.
Split on it:

| | n | siglip2 | pixel | delta |
|---|---|---|---|---|
| image was a training pair | 303 | 0.9371 | 0.9647 | +0.0276 |
| image was not | 557 | 0.9325 | 0.9528 | +0.0203 |

The unseen half keeps three quarters of the gain, and pixelgpt's held-out rows
(+0.0123) are the leak-free floor. So the answer to entry 11 is yes with a
number: the cutover is safe per source, and the slice it helps most is the one
this file has been calling text-poor.
